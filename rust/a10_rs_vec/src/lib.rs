//! Standalone PyO3 + Rayon L3 vectorized environment (`a10_rs_vec.AsyncPackedVecEnv`)
//! for Slay the Spire 2 (`sts2-e2e`).
//!
//! Eliminates Python multiprocessing, Pipe pickling, Python `Tok` object creation,
//! and dense `to_batch` CPU padding by stepping environments, tokenizing (`priv_=true`),
//! filtering `TF_HIDDEN` tokens, remapping `cls_tok`/`pool_tok` indices, computing
//! honest transition feedback `fb` (8 floats) + `aux_tgt` (5 floats), and packing
//! zero-padding `CompactPackedHost` arrays directly inside background Rust threads
//! powered by a shared Rayon thread pool — with ZERO GIL held during stepping/packing.

use std::ffi::{c_int, c_long};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{mpsc, Arc, Once};
use std::thread::{self, JoinHandle};

use half::f16;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyDict, PyList};
use rayon::prelude::*;

use sts2_core::GameVersion;
use sts2_e2e::build::Scope as BuildScope;
use sts2_e2e::schema::{self, N_CAT, N_CONT, TF_HIDDEN};
use sts2_e2e::tokens::{self, TokCache, TokRow};
use sts2_e2e::train::{Caps, SegmentSpec, StepError, TrainEnv, TrainStep, F9_QUEUE_MAX};
use sts2_wire::run_builder::{build_run, RunOptions};

// Lock-free per-thread heaps for Rayon workers (matches sts2-py/src/allocator.rs).
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const MI_OPTION_PURGE_DELAY: c_int = 15;

extern "C" {
    fn mi_option_set(option: c_int, value: c_long);
}

fn mimalloc_never_purge() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: `MI_OPTION_PURGE_DELAY` (15) is a valid mimalloc option index;
        // called once during module init before worker threads start.
        unsafe { mi_option_set(MI_OPTION_PURGE_DELAY, -1) };
    });
}

// Compile-time verified schema indices matching `a10_spire/env_pool.py`.
const COL_ACT: usize = schema::xf("R_ACT");
const COL_FLOOR: usize = schema::xf("R_FLOOR");
const COL_HP_FRAC: usize = schema::xf("R_HP_FRAC");

const FEEDBACK_DIM: usize = 8;
const AUX_TARGET_DIM: usize = 5;
const SEED_MOD: i64 = (1i64 << 31) - 1; // 2^31 - 1 = 2_147_483_647

// Static assertion that our per-slot state can safely move to background/Rayon threads.
fn _assert_send<T: Send>() {}
fn _check_slot_send() {
    _assert_send::<Slot>();
    _assert_send::<PackedBatch>();
}

fn panic_msg(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| p.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "Rust panic".to_owned())
}

/// Exact bit-for-bit twin of `env_pool.extract_honest_scalars(tok)`:
/// reads `(hp_frac, floor_norm, act_norm, in_combat)` strictly from token 0's
/// float16 `cont` row (matching Python `float(tok.cont[0, col])` -> f64).
#[inline]
fn extract_honest_scalars(tok: &TokRow) -> (f64, f64, f64, f64) {
    let hp = f16::from_bits(tok.cont[COL_HP_FRAC]).to_f64();
    let fl = f16::from_bits(tok.cont[COL_FLOOR]).to_f64();
    let act = f16::from_bits(tok.cont[COL_ACT]).to_f64();
    let cm = if tok.is_combat { 1.0 } else { 0.0 };
    (hp, fl, act, cm)
}

#[derive(Clone, Debug)]
struct EpisodeRecord {
    won: bool,
    floor: i64,
    act: i64,
    bosses: i64,
    total_reward: f64,
    rows: usize,
    outcome: String,
    seed: i64,
    error: bool,
}

struct SlotStepResult {
    tok: TokRow,
    reward: f32,
    done: bool,
    fb: [f32; FEEDBACK_DIM],
    aux: [f32; AUX_TARGET_DIM],
    episode: Option<EpisodeRecord>,
}

/// One live real-STS2 environment slot (exact Rust twin of `env_pool.RunSlot`).
struct Slot {
    character: String,
    ascension: u8,
    game_version_str: String,
    game_version: GameVersion,
    chars_flag: bool,
    next_seed: i64,
    seed_stride: i64,
    env: Option<TrainEnv>,
    cache: TokCache,
    cur_n_classes: usize,
    hp_frac: f64,
    floor_norm: f64,
    act_norm: f64,
    is_combat: f64,
}

impl Slot {
    fn new(
        character: String,
        ascension: u8,
        game_version_str: String,
        game_version: GameVersion,
        chars_flag: bool,
        next_seed: i64,
        seed_stride: i64,
    ) -> Self {
        let mut cache = TokCache::new();
        cache.set_chars(chars_flag);
        Self {
            character,
            ascension,
            game_version_str,
            game_version,
            chars_flag,
            next_seed,
            seed_stride,
            env: None,
            cache,
            cur_n_classes: 0,
            hp_frac: 1.0,
            floor_norm: 0.0,
            act_norm: 0.333,
            is_combat: 0.0,
        }
    }

    /// Open a fresh real `TrainEnv` and advance to its first stored decision
    /// (exact twin of `_open_rs_env` + `RunSlot.start_new`).
    fn start_new(&mut self) -> Result<(TokRow, [f32; FEEDBACK_DIM]), String> {
        let _scope = BuildScope::enter(self.game_version);
        let mut cur_seed = self.next_seed.rem_euclid(SEED_MOD);
        let mut last_err = String::new();

        for _ in 0..32 {
            let attempt = catch_unwind(AssertUnwindSafe(|| -> Result<(TrainEnv, TokCache, TokRow), String> {
                let opts = RunOptions {
                    seed: cur_seed as i32,
                    character: &self.character,
                    ascension_level: self.ascension,
                    neow_start: true,
                    interactive_potion_swap: true,
                    act1: "roll",
                    game_version: Some(&self.game_version_str),
                    mode: Some("agent"),
                    ..RunOptions::default()
                };
                let (rm, _eff_seed) = build_run(&opts)?;
                let spec = SegmentSpec {
                    first_ooc: false,
                    capture: false,
                    f9_seed: (cur_seed as u64) << 32,
                    f9_rate: 0.0,
                    caps: Caps::default(),
                    f9_queue_max: F9_QUEUE_MAX,
                    game_version: Some(self.game_version),
                };
                let mut env = TrainEnv::new(rm, cur_seed, spec);
                let step = env.reset().map_err(|e| e.to_string())?;
                match step {
                    TrainStep::Decision { .. } => {
                        let d = env
                            .decision()
                            .ok_or_else(|| "reset returned Decision without pending decision".to_owned())?;
                        let mut cache = TokCache::new();
                        cache.set_chars(self.chars_flag);
                        let tok = tokens::encode_with(d, env.rm(), &mut cache, None, true, true)?;
                        Ok((env, cache, tok))
                    }
                    TrainStep::Terminal(t) => Err(format!("run terminated on reset: {}", t.outcome)),
                }
            }));

            match attempt {
                Ok(Ok((env, cache, tok))) => {
                    self.next_seed = (self.next_seed + self.seed_stride).rem_euclid(SEED_MOD);
                    self.cur_n_classes = tok.cls_tok.len();
                    let (hp, fl, act_n, cm) = extract_honest_scalars(&tok);
                    self.hp_frac = hp;
                    self.floor_norm = fl;
                    self.act_norm = act_n;
                    self.is_combat = cm;
                    self.env = Some(env);
                    self.cache = cache;
                    return Ok((tok, [0.0f32; FEEDBACK_DIM]));
                }
                Ok(Err(e)) => {
                    last_err = e;
                }
                Err(p) => {
                    last_err = format!("PanicException: {}", panic_msg(&*p));
                }
            }
            cur_seed = (cur_seed + 1).rem_euclid(SEED_MOD);
        }

        Err(format!(
            "Failed to start TrainEnv near seed={} ({} A{}): {}",
            self.next_seed, self.character, self.ascension, last_err
        ))
    }

    /// Apply `action`, returning next observation, reward, done, causal `fb`,
    /// `aux_tgt`, and optional completed episode record (exact twin of `RunSlot.step`).
    fn step(&mut self, action: i64) -> Result<SlotStepResult, String> {
        let _scope = BuildScope::enter(self.game_version);
        if self.env.is_none() {
            return Err("AsyncPackedVecEnv: must call reset_grouped() before stepping".to_owned());
        }

        let act = if action < 0 || (action as usize) >= self.cur_n_classes {
            0usize
        } else {
            action as usize
        };

        let prev_hp = self.hp_frac;
        let prev_fl = self.floor_norm;
        let prev_cm = self.is_combat;

        // Mirrors `PyE2eTrainEnv::guarded`: a panic once started ends the segment as
        // `outcome="error"` (`TrainStep::Terminal`), while `StepError` is caught as error.
        let step_res: Result<TrainStep, StepError> = {
            let env = self.env.as_mut().expect("checked above");
            match catch_unwind(AssertUnwindSafe(|| env.step(act))) {
                Ok(r) => r,
                Err(p) if env.started() => Ok(env.fail("PanicException", panic_msg(&*p))),
                Err(p) => Err(StepError::Raise {
                    etype: "PanicException",
                    msg: panic_msg(&*p),
                }),
            }
        };

        match step_res {
            Ok(TrainStep::Decision { reward, .. }) => {
                let tok_res = {
                    let env = self.env.as_ref().expect("checked above");
                    let d = env.decision();
                    match d {
                        Some(dec) => {
                            let rm = env.rm();
                            let cache = &mut self.cache;
                            catch_unwind(AssertUnwindSafe(|| {
                                tokens::encode_with(dec, rm, cache, None, true, true)
                            }))
                            .unwrap_or_else(|p| Err(format!("PanicException: {}", panic_msg(&*p))))
                        }
                        None => Err("missing pending decision".to_owned()),
                    }
                };

                match tok_res {
                    Ok(tok) => {
                        let rew = reward;
                        let (hp, fl, act_n, cm) = extract_honest_scalars(&tok);
                        let hp_d = hp - prev_hp;
                        let fl_d = fl - prev_fl;
                        let entered = if prev_cm < 0.5 && cm > 0.5 { 1.0 } else { 0.0 };
                        let exited = if prev_cm > 0.5 && cm < 0.5 { 1.0 } else { 0.0 };

                        self.cur_n_classes = tok.cls_tok.len();
                        self.hp_frac = hp;
                        self.floor_norm = fl;
                        self.act_norm = act_n;
                        self.is_combat = cm;

                        let fb = [
                            (rew * 10.0) as f32,
                            prev_cm as f32,
                            cm as f32,
                            entered as f32,
                            exited as f32,
                            (hp_d * 4.0) as f32,
                            (fl_d * 20.0) as f32,
                            act_n as f32,
                        ];
                        let aux = [
                            (hp_d * 4.0) as f32,
                            (rew * 10.0) as f32,
                            cm as f32,
                            exited as f32,
                            0.0f32,
                        ];
                        Ok(SlotStepResult {
                            tok,
                            reward: rew as f32,
                            done: false,
                            fb,
                            aux,
                            episode: None,
                        })
                    }
                    Err(_tok_err) => {
                        let seed = self.env.as_ref().map_or(0, TrainEnv::seed);
                        let aux = [(-prev_hp) as f32, 0.0, 0.0, 0.0, 1.0];
                        let ep = EpisodeRecord {
                            won: false,
                            floor: 0,
                            act: 1,
                            bosses: 0,
                            total_reward: 0.0,
                            rows: 0,
                            outcome: "error".to_owned(),
                            seed,
                            error: true,
                        };
                        let (tok, fb) = self.start_new()?;
                        Ok(SlotStepResult {
                            tok,
                            reward: 0.0f32,
                            done: true,
                            fb,
                            aux,
                            episode: Some(ep),
                        })
                    }
                }
            }
            Ok(TrainStep::Terminal(term)) => {
                let seed = self.env.as_ref().map_or(0, TrainEnv::seed);
                let rew = term.reward;
                let won = term.won;
                let aux = [
                    (if won { 0.0 } else { -prev_hp * 4.0 }) as f32,
                    (rew * 10.0) as f32,
                    0.0f32,
                    if won { 1.0f32 } else { 0.0f32 },
                    if won { 0.0f32 } else { 1.0f32 },
                ];
                let ep = EpisodeRecord {
                    won,
                    floor: term.floor,
                    act: term.act,
                    bosses: term.bosses,
                    total_reward: term.total_reward,
                    rows: term.rows,
                    outcome: term.outcome.to_owned(),
                    seed,
                    error: false,
                };
                let (tok, fb) = self.start_new()?;
                Ok(SlotStepResult {
                    tok,
                    reward: rew as f32,
                    done: true,
                    fb,
                    aux,
                    episode: Some(ep),
                })
            }
            Err(_step_err) => {
                let seed = self.env.as_ref().map_or(0, TrainEnv::seed);
                let aux = [(-prev_hp) as f32, 0.0, 0.0, 0.0, 1.0];
                let ep = EpisodeRecord {
                    won: false,
                    floor: 0,
                    act: 1,
                    bosses: 0,
                    total_reward: 0.0,
                    rows: 0,
                    outcome: "error".to_owned(),
                    seed,
                    error: true,
                };
                let (tok, fb) = self.start_new()?;
                Ok(SlotStepResult {
                    tok,
                    reward: 0.0f32,
                    done: true,
                    fb,
                    aux,
                    episode: Some(ep),
                })
            }
        }
    }
}

/// Zero-padding sparse packed host batch (exact Rust twin of `CompactPackedHost`).
struct PackedBatch {
    b: usize,
    max_len: i32,
    vmax_len: i32,
    max_opt: i32,
    n_vis_tot: usize,
    n_priv_tot: usize,
    // Honest visible tokens (TF_HIDDEN stripped)
    cat: Vec<i16>,       // [N * 32]
    cont: Vec<u16>,      // [N * 210] f16 bits
    sec: Vec<i8>,        // [N]
    cu: Vec<i32>,        // [B + 1]
    // Sparse honest pools
    pool_tok: Vec<i32>,  // [P]
    pool_vid: Vec<i32>,  // [P]
    pool_w: Vec<u16>,    // [P] f16 bits
    // Action classes
    cls_tok: Vec<i32>,   // [C]
    cls_kind: Vec<u8>,   // [C]
    cls_row: Vec<i32>,   // [C]
    cls_col: Vec<i32>,   // [C]
    n_classes: Vec<i32>, // [B]
    dtype: Vec<u8>,      // [B]
    is_combat: Vec<u8>,  // [B] (0 or 1 -> np.bool_)
    // Value-only PRIV tokens
    pcat: Vec<i16>,      // [Np * 32]
    pcont: Vec<u16>,     // [Np * 210] f16 bits
    psec: Vec<i8>,       // [Np]
    ppool_tok: Vec<i32>, // [Pp]
    ppool_vid: Vec<i32>, // [Pp]
    ppool_w: Vec<u16>,   // [Pp] f16 bits
    vcu: Vec<i32>,       // [B + 1]
    h_dst: Vec<i32>,     // [N]
    p_dst: Vec<i32>,     // [Np]
}

impl PackedBatch {
    /// Pack a slice of `TokRow`s directly into zero-padding `CompactPackedHost` format,
    /// stripping `TF_HIDDEN` tokens and remapping `cls_tok`/`pool_tok` to global packed
    /// visible token indices. Bit-for-bit identical to `row_batch_to_compact_packed`.
    fn from_tok_rows<'a>(rows: impl ExactSizeIterator<Item = &'a TokRow> + Clone) -> Self {
        let b = rows.len();
        let mut tot_vis: usize = 0;
        let mut tot_priv: usize = 0;
        let mut tot_pool: usize = 0;
        let mut tot_ppool: usize = 0;
        let mut tot_cls: usize = 0;
        let mut max_len: i32 = 0;
        let mut vmax_len: i32 = 0;
        let mut max_opt: i32 = if b > 0 { 0 } else { 1 };

        // Pass 1: count visible tokens & total sizes for exact single-shot allocations.
        let mut row_has_hidden: Vec<bool> = Vec::with_capacity(b);
        for r in rows.clone() {
            let mut n_vis_b: usize = 0;
            let mut any_hidden = false;
            for &f in &r.tok_flags {
                if (f & TF_HIDDEN) == 0 {
                    n_vis_b += 1;
                } else {
                    any_hidden = true;
                }
            }
            row_has_hidden.push(any_hidden);
            let n_priv_b = r.psec.len();
            let n_cls_b = r.cls_tok.len();
            tot_vis += n_vis_b;
            tot_priv += n_priv_b;
            tot_pool += r.pool_tok.len();
            tot_ppool += r.ppool_tok.len();
            tot_cls += n_cls_b;
            max_len = max_len.max(n_vis_b as i32);
            vmax_len = vmax_len.max((n_vis_b + n_priv_b) as i32);
            max_opt = max_opt.max(n_cls_b as i32);
        }

        let mut cat = Vec::with_capacity(tot_vis * N_CAT);
        let mut cont = Vec::with_capacity(tot_vis * N_CONT);
        let mut sec = Vec::with_capacity(tot_vis);
        let mut cu = Vec::with_capacity(b + 1);
        let mut pool_tok = Vec::with_capacity(tot_pool);
        let mut pool_vid = Vec::with_capacity(tot_pool);
        let mut pool_w = Vec::with_capacity(tot_pool);
        let mut cls_tok = Vec::with_capacity(tot_cls);
        let mut cls_kind = Vec::with_capacity(tot_cls);
        let mut cls_row = Vec::with_capacity(tot_cls);
        let mut cls_col = Vec::with_capacity(tot_cls);
        let mut n_classes = Vec::with_capacity(b);
        let mut dtype = Vec::with_capacity(b);
        let mut is_combat = Vec::with_capacity(b);
        let mut pcat = Vec::with_capacity(tot_priv * N_CAT);
        let mut pcont = Vec::with_capacity(tot_priv * N_CONT);
        let mut psec = Vec::with_capacity(tot_priv);
        let mut ppool_tok = Vec::with_capacity(tot_ppool);
        let mut ppool_vid = Vec::with_capacity(tot_ppool);
        let mut ppool_w = Vec::with_capacity(tot_ppool);
        let mut vcu = Vec::with_capacity(b + 1);
        let mut h_dst = Vec::with_capacity(tot_vis);
        let mut p_dst = Vec::with_capacity(tot_priv);

        cu.push(0i32);
        vcu.push(0i32);

        let mut vis_map: Vec<i32> = Vec::with_capacity(128);
        let mut cur_tok_off: i32 = 0;
        let mut cur_v_off: i32 = 0;
        let mut cur_pv_off: i32 = 0;

        for (bi, (r, &has_hidden)) in rows.zip(row_has_hidden.iter()).enumerate() {
            let n_vis_b: i32;
            if !has_hidden {
                cat.extend_from_slice(&r.cat);
                cont.extend_from_slice(&r.cont);
                sec.extend(r.sec.iter().map(|&s| s as i8));
                n_vis_b = r.sec.len() as i32;

                for &ct in &r.cls_tok {
                    cls_tok.push(cur_tok_off + i32::from(ct));
                }
                for &pt in &r.pool_tok {
                    pool_tok.push(cur_tok_off + i32::from(pt));
                }
            } else {
                vis_map.clear();
                let mut v_idx = cur_tok_off;
                for (t, &f) in r.tok_flags.iter().enumerate() {
                    if (f & TF_HIDDEN) == 0 {
                        vis_map.push(v_idx);
                        cat.extend_from_slice(&r.cat[t * N_CAT..(t + 1) * N_CAT]);
                        cont.extend_from_slice(&r.cont[t * N_CONT..(t + 1) * N_CONT]);
                        sec.push(r.sec[t] as i8);
                        v_idx += 1;
                    } else {
                        vis_map.push(-1);
                    }
                }
                n_vis_b = v_idx - cur_tok_off;

                for &ct in &r.cls_tok {
                    let mapped = vis_map[usize::from(ct)];
                    debug_assert!(mapped >= 0, "cls_tok pointed to TF_HIDDEN token");
                    cls_tok.push(mapped);
                }
                for &pt in &r.pool_tok {
                    let mapped = vis_map[usize::from(pt)];
                    debug_assert!(mapped >= 0, "pool_tok pointed to TF_HIDDEN token");
                    pool_tok.push(mapped);
                }
            }

            let n_priv_b = r.psec.len() as i32;
            let n_cls_b = r.cls_tok.len() as i32;

            cu.push(cur_tok_off + n_vis_b);
            vcu.push(cur_v_off + n_vis_b + n_priv_b);
            h_dst.extend((0..n_vis_b).map(|k| cur_v_off + k));

            cls_kind.extend_from_slice(&r.cls_kind);
            cls_row.extend(std::iter::repeat_n(bi as i32, r.cls_tok.len()));
            cls_col.extend(0..n_cls_b);
            n_classes.push(n_cls_b);
            dtype.push(r.dtype);
            is_combat.push(u8::from(r.is_combat));

            pool_vid.extend(r.pool_vid.iter().map(|&v| i32::from(v)));
            pool_w.extend_from_slice(&r.pool_w);

            if n_priv_b > 0 {
                pcat.extend_from_slice(&r.pcat);
                pcont.extend_from_slice(&r.pcont);
                psec.extend(r.psec.iter().map(|&s| s as i8));
                p_dst.extend((0..n_priv_b).map(|k| cur_v_off + n_vis_b + k));
            }
            if !r.ppool_tok.is_empty() {
                ppool_tok.extend(r.ppool_tok.iter().map(|&t| cur_pv_off + i32::from(t)));
                ppool_vid.extend(r.ppool_vid.iter().map(|&v| i32::from(v)));
                ppool_w.extend_from_slice(&r.ppool_w);
            }

            cur_tok_off += n_vis_b;
            cur_v_off += n_vis_b + n_priv_b;
            cur_pv_off += n_priv_b;
        }

        Self {
            b,
            max_len,
            vmax_len,
            max_opt,
            n_vis_tot: tot_vis,
            n_priv_tot: tot_priv,
            cat,
            cont,
            sec,
            cu,
            pool_tok,
            pool_vid,
            pool_w,
            cls_tok,
            cls_kind,
            cls_row,
            cls_col,
            n_classes,
            dtype,
            is_combat,
            pcat,
            pcont,
            psec,
            ppool_tok,
            ppool_vid,
            ppool_w,
            vcu,
            h_dst,
            p_dst,
        }
    }

    /// Merge two packed batches (`[p0; p1]`) with shifted offsets (used by `step_all`).
    fn concat(p0: Self, p1: Self) -> Self {
        if p0.b == 0 {
            return p1;
        }
        if p1.b == 0 {
            return p0;
        }
        let b = p0.b + p1.b;
        let tok_off = p0.n_vis_tot as i32;
        let priv_off = p0.n_priv_tot as i32;
        let v_off = *p0.vcu.last().unwrap_or(&0);
        let row_off = p0.b as i32;

        let mut cat = p0.cat;
        cat.extend_from_slice(&p1.cat);
        let mut cont = p0.cont;
        cont.extend_from_slice(&p1.cont);
        let mut sec = p0.sec;
        sec.extend_from_slice(&p1.sec);

        let mut cu = p0.cu;
        cu.reserve(p1.b);
        cu.extend(p1.cu[1..].iter().map(|&x| x + tok_off));

        let mut pool_tok = p0.pool_tok;
        pool_tok.reserve(p1.pool_tok.len());
        pool_tok.extend(p1.pool_tok.iter().map(|&x| x + tok_off));
        let mut pool_vid = p0.pool_vid;
        pool_vid.extend_from_slice(&p1.pool_vid);
        let mut pool_w = p0.pool_w;
        pool_w.extend_from_slice(&p1.pool_w);

        let mut cls_tok = p0.cls_tok;
        cls_tok.reserve(p1.cls_tok.len());
        cls_tok.extend(p1.cls_tok.iter().map(|&x| x + tok_off));
        let mut cls_kind = p0.cls_kind;
        cls_kind.extend_from_slice(&p1.cls_kind);
        let mut cls_row = p0.cls_row;
        cls_row.reserve(p1.cls_row.len());
        cls_row.extend(p1.cls_row.iter().map(|&x| x + row_off));
        let mut cls_col = p0.cls_col;
        cls_col.extend_from_slice(&p1.cls_col);

        let mut n_classes = p0.n_classes;
        n_classes.extend_from_slice(&p1.n_classes);
        let mut dtype = p0.dtype;
        dtype.extend_from_slice(&p1.dtype);
        let mut is_combat = p0.is_combat;
        is_combat.extend_from_slice(&p1.is_combat);

        let mut pcat = p0.pcat;
        pcat.extend_from_slice(&p1.pcat);
        let mut pcont = p0.pcont;
        pcont.extend_from_slice(&p1.pcont);
        let mut psec = p0.psec;
        psec.extend_from_slice(&p1.psec);

        let mut ppool_tok = p0.ppool_tok;
        ppool_tok.reserve(p1.ppool_tok.len());
        ppool_tok.extend(p1.ppool_tok.iter().map(|&x| x + priv_off));
        let mut ppool_vid = p0.ppool_vid;
        ppool_vid.extend_from_slice(&p1.ppool_vid);
        let mut ppool_w = p0.ppool_w;
        ppool_w.extend_from_slice(&p1.ppool_w);

        let mut vcu = p0.vcu;
        vcu.reserve(p1.b);
        vcu.extend(p1.vcu[1..].iter().map(|&x| x + v_off));

        let mut h_dst = p0.h_dst;
        h_dst.reserve(p1.h_dst.len());
        h_dst.extend(p1.h_dst.iter().map(|&x| x + v_off));

        let mut p_dst = p0.p_dst;
        p_dst.reserve(p1.p_dst.len());
        p_dst.extend(p1.p_dst.iter().map(|&x| x + v_off));

        Self {
            b,
            max_len: p0.max_len.max(p1.max_len),
            vmax_len: p0.vmax_len.max(p1.vmax_len),
            max_opt: p0.max_opt.max(p1.max_opt),
            n_vis_tot: p0.n_vis_tot + p1.n_vis_tot,
            n_priv_tot: p0.n_priv_tot + p1.n_priv_tot,
            cat,
            cont,
            sec,
            cu,
            pool_tok,
            pool_vid,
            pool_w,
            cls_tok,
            cls_kind,
            cls_row,
            cls_col,
            n_classes,
            dtype,
            is_combat,
            pcat,
            pcont,
            psec,
            ppool_tok,
            ppool_vid,
            ppool_w,
            vcu,
            h_dst,
            p_dst,
        }
    }
}

enum GroupCmd {
    Reset,
    Step(Vec<i64>),
    Shutdown,
}

enum GroupOut {
    Reset {
        packed: PackedBatch,
        fb: Vec<f32>,
    },
    Step {
        packed: PackedBatch,
        rewards: Vec<f32>,
        dones: Vec<u8>,
        fb: Vec<f32>,
        aux_tgt: Vec<f32>,
        episodes: Vec<EpisodeRecord>,
    },
}

struct GroupWorker {
    range: (usize, usize),
    cmd_tx: Option<mpsc::Sender<GroupCmd>>,
    res_rx: mpsc::Receiver<Result<GroupOut, String>>,
    handle: Option<JoinHandle<()>>,
    in_flight: bool,
}

impl GroupWorker {
    fn spawn(
        group_id: usize,
        range: (usize, usize),
        mut slots: Vec<Slot>,
        pool: Arc<rayon::ThreadPool>,
    ) -> Result<Self, String> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<GroupCmd>();
        let (res_tx, res_rx) = mpsc::channel::<Result<GroupOut, String>>();

        let handle = thread::Builder::new()
            .name(format!("a10-coord-{group_id}"))
            .spawn(move || {
                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        GroupCmd::Shutdown => break,
                        GroupCmd::Reset => {
                            let res = pool.install(|| {
                                slots
                                    .par_iter_mut()
                                    .map(Slot::start_new)
                                    .collect::<Result<Vec<(TokRow, [f32; FEEDBACK_DIM])>, String>>()
                            });
                            let out = res.map(|items| {
                                let packed =
                                    PackedBatch::from_tok_rows(items.iter().map(|(tok, _)| tok));
                                let mut fb = Vec::with_capacity(items.len() * FEEDBACK_DIM);
                                for (_, f) in &items {
                                    fb.extend_from_slice(f);
                                }
                                GroupOut::Reset { packed, fb }
                            });
                            if res_tx.send(out).is_err() {
                                break;
                            }
                        }
                        GroupCmd::Step(actions) => {
                            let res = pool.install(|| {
                                slots
                                    .par_iter_mut()
                                    .zip(actions.par_iter())
                                    .map(|(slot, &act)| slot.step(act))
                                    .collect::<Result<Vec<SlotStepResult>, String>>()
                            });
                            let out = res.map(|items| {
                                let n = items.len();
                                let packed =
                                    PackedBatch::from_tok_rows(items.iter().map(|r| &r.tok));
                                let mut rewards = Vec::with_capacity(n);
                                let mut dones = Vec::with_capacity(n);
                                let mut fb = Vec::with_capacity(n * FEEDBACK_DIM);
                                let mut aux_tgt = Vec::with_capacity(n * AUX_TARGET_DIM);
                                let mut episodes = Vec::new();
                                for r in items {
                                    rewards.push(r.reward);
                                    dones.push(u8::from(r.done));
                                    fb.extend_from_slice(&r.fb);
                                    aux_tgt.extend_from_slice(&r.aux);
                                    if let Some(ep) = r.episode {
                                        episodes.push(ep);
                                    }
                                }
                                GroupOut::Step {
                                    packed,
                                    rewards,
                                    dones,
                                    fb,
                                    aux_tgt,
                                    episodes,
                                }
                            });
                            if res_tx.send(out).is_err() {
                                break;
                            }
                        }
                    }
                }
            })
            .map_err(|e| format!("failed to spawn group coordinator {group_id}: {e}"))?;

        Ok(Self {
            range,
            cmd_tx: Some(cmd_tx),
            res_rx,
            handle: Some(handle),
            in_flight: false,
        })
    }

    fn size(&self) -> usize {
        self.range.1 - self.range.0
    }

    fn recv_mut(&mut self) -> Result<Result<GroupOut, String>, mpsc::RecvError> {
        self.res_rx.recv()
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.cmd_tx.take() {
            let _ = tx.send(GroupCmd::Shutdown);
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        self.in_flight = false;
    }
}

/// Cached NumPy constructor & dtype handles for fast writable zero-copy ndarray creation
/// over `PyByteArray` (100% `abi3-py311` + NumPy 1.x/2.x compatible, zero extra crate deps).
struct NumpyApi {
    ndarray: Py<PyAny>,
    dt_i16: Py<PyAny>,
    dt_f16: Py<PyAny>,
    dt_i8: Py<PyAny>,
    dt_u8: Py<PyAny>,
    dt_i32: Py<PyAny>,
    dt_f32: Py<PyAny>,
    dt_bool: Py<PyAny>,
}

#[inline]
fn slice_as_bytes<T: Copy>(s: &[T]) -> &[u8] {
    if s.is_empty() {
        return &[];
    }
    // SAFETY: `T` is a plain primitive integer/float/byte with initialized memory;
    // the returned slice borrows `s` for its exact byte length.
    unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<u8>(), std::mem::size_of_val(s)) }
}

impl NumpyApi {
    fn import(py: Python<'_>) -> PyResult<Self> {
        let np = py.import("numpy")?;
        let dtype_fn = np.getattr("dtype")?;
        Ok(Self {
            ndarray: np.getattr("ndarray")?.unbind(),
            dt_i16: dtype_fn.call1(("int16",))?.unbind(),
            dt_f16: dtype_fn.call1(("float16",))?.unbind(),
            dt_i8: dtype_fn.call1(("int8",))?.unbind(),
            dt_u8: dtype_fn.call1(("uint8",))?.unbind(),
            dt_i32: dtype_fn.call1(("int32",))?.unbind(),
            dt_f32: dtype_fn.call1(("float32",))?.unbind(),
            dt_bool: dtype_fn.call1(("bool",))?.unbind(),
        })
    }

    #[inline]
    fn arr_1d<'py, T: Copy>(
        &self,
        py: Python<'py>,
        data: &[T],
        dt: &Py<PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let ba = PyByteArray::new(py, slice_as_bytes(data));
        self.ndarray.bind(py).call1(((data.len(),), dt.bind(py), ba))
    }

    #[inline]
    fn arr_2d<'py, T: Copy>(
        &self,
        py: Python<'py>,
        data: &[T],
        rows: usize,
        cols: usize,
        dt: &Py<PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        debug_assert_eq!(data.len(), rows * cols);
        let ba = PyByteArray::new(py, slice_as_bytes(data));
        self.ndarray
            .bind(py)
            .call1(((rows, cols), dt.bind(py), ba))
    }

    fn packed_to_pydict<'py>(
        &self,
        py: Python<'py>,
        p: &PackedBatch,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("B", p.b)?;
        d.set_item("max_len", p.max_len)?;
        d.set_item("vmax_len", p.vmax_len)?;
        d.set_item("max_opt", p.max_opt)?;
        d.set_item("cat", self.arr_2d(py, &p.cat, p.n_vis_tot, N_CAT, &self.dt_i16)?)?;
        d.set_item("cont", self.arr_2d(py, &p.cont, p.n_vis_tot, N_CONT, &self.dt_f16)?)?;
        d.set_item("sec", self.arr_1d(py, &p.sec, &self.dt_i8)?)?;
        d.set_item("cu", self.arr_1d(py, &p.cu, &self.dt_i32)?)?;
        d.set_item("pool_tok", self.arr_1d(py, &p.pool_tok, &self.dt_i32)?)?;
        d.set_item("pool_vid", self.arr_1d(py, &p.pool_vid, &self.dt_i32)?)?;
        d.set_item("pool_w", self.arr_1d(py, &p.pool_w, &self.dt_f16)?)?;
        d.set_item("cls_tok", self.arr_1d(py, &p.cls_tok, &self.dt_i32)?)?;
        d.set_item("cls_kind", self.arr_1d(py, &p.cls_kind, &self.dt_u8)?)?;
        d.set_item("cls_row", self.arr_1d(py, &p.cls_row, &self.dt_i32)?)?;
        d.set_item("cls_col", self.arr_1d(py, &p.cls_col, &self.dt_i32)?)?;
        d.set_item("n_classes", self.arr_1d(py, &p.n_classes, &self.dt_i32)?)?;
        d.set_item("dtype", self.arr_1d(py, &p.dtype, &self.dt_u8)?)?;
        d.set_item("is_combat", self.arr_1d(py, &p.is_combat, &self.dt_bool)?)?;
        d.set_item("pcat", self.arr_2d(py, &p.pcat, p.n_priv_tot, N_CAT, &self.dt_i16)?)?;
        d.set_item("pcont", self.arr_2d(py, &p.pcont, p.n_priv_tot, N_CONT, &self.dt_f16)?)?;
        d.set_item("psec", self.arr_1d(py, &p.psec, &self.dt_i8)?)?;
        d.set_item("ppool_tok", self.arr_1d(py, &p.ppool_tok, &self.dt_i32)?)?;
        d.set_item("ppool_vid", self.arr_1d(py, &p.ppool_vid, &self.dt_i32)?)?;
        d.set_item("ppool_w", self.arr_1d(py, &p.ppool_w, &self.dt_f16)?)?;
        d.set_item("vcu", self.arr_1d(py, &p.vcu, &self.dt_i32)?)?;
        d.set_item("h_dst", self.arr_1d(py, &p.h_dst, &self.dt_i32)?)?;
        d.set_item("p_dst", self.arr_1d(py, &p.p_dst, &self.dt_i32)?)?;
        Ok(d)
    }

    fn episodes_to_pylist<'py>(
        py: Python<'py>,
        episodes: &[EpisodeRecord],
    ) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for ep in episodes {
            let d = PyDict::new(py);
            d.set_item("won", ep.won)?;
            d.set_item("floor", ep.floor)?;
            d.set_item("act", ep.act)?;
            d.set_item("bosses", ep.bosses)?;
            d.set_item("total_reward", ep.total_reward)?;
            d.set_item("rows", ep.rows)?;
            d.set_item("outcome", &ep.outcome)?;
            d.set_item("seed", ep.seed)?;
            if ep.error {
                d.set_item("error", true)?;
            }
            list.append(d)?;
        }
        Ok(list)
    }
}

/// Fast extraction of 1D integer actions from NumPy arrays (`int64`/`int32`), Python lists,
/// tuples, or CPU tensors.
fn extract_actions(py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    if let Ok(buf) = PyBuffer::<i64>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            if let Some(slice) = buf.as_slice(py) {
                return Ok(slice.iter().map(|c| c.get()).collect());
            }
        }
    }
    if let Ok(buf) = PyBuffer::<i32>::get(obj) {
        if buf.dimensions() == 1 && buf.is_c_contiguous() {
            if let Some(slice) = buf.as_slice(py) {
                return Ok(slice.iter().map(|c| i64::from(c.get())).collect());
            }
        }
    }
    let mut out = Vec::new();
    for item in obj.try_iter()? {
        out.push(item?.extract::<i64>()?);
    }
    Ok(out)
}

/// Double-buffered Rayon-parallel native Rust VecEnv emitting zero-padding
/// `CompactPackedHost` dicts directly without Python multiprocessing or `to_batch`.
#[pyclass(name = "AsyncPackedVecEnv", module = "a10_rs_vec", unsendable)]
pub struct AsyncPackedVecEnv {
    n_envs: usize,
    n_threads: usize,
    groups: [GroupWorker; 2],
    np_api: NumpyApi,
    closed: bool,
}

impl Drop for AsyncPackedVecEnv {
    fn drop(&mut self) {
        if !self.closed {
            self.groups[0].shutdown();
            self.groups[1].shutdown();
            self.closed = true;
        }
    }
}

impl AsyncPackedVecEnv {
    fn ensure_open(&self) -> PyResult<()> {
        if self.closed {
            return Err(PyRuntimeError::new_err("AsyncPackedVecEnv is closed"));
        }
        Ok(())
    }

    fn step_tuple<'py>(
        &self,
        py: Python<'py>,
        packed: &PackedBatch,
        rewards: &[f32],
        dones: &[u8],
        fb: &[f32],
        aux_tgt: &[f32],
        episodes: &[EpisodeRecord],
    ) -> PyResult<PyObject> {
        let b = packed.b;
        let pack_dict = self.np_api.packed_to_pydict(py, packed)?;
        let rew_arr = self.np_api.arr_1d(py, rewards, &self.np_api.dt_f32)?;
        let done_arr = self.np_api.arr_1d(py, dones, &self.np_api.dt_bool)?;
        let fb_arr = self
            .np_api
            .arr_2d(py, fb, b, FEEDBACK_DIM, &self.np_api.dt_f32)?;
        let aux_arr = self
            .np_api
            .arr_2d(py, aux_tgt, b, AUX_TARGET_DIM, &self.np_api.dt_f32)?;
        let ep_list = NumpyApi::episodes_to_pylist(py, episodes)?;
        Ok((pack_dict, rew_arr, done_arr, fb_arr, aux_arr, ep_list)
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }
}

#[pymethods]
impl AsyncPackedVecEnv {
    #[new]
    #[pyo3(signature = (
        n_envs,
        character = "Ironclad",
        ascension = 0,
        seed_base = 1_000_000_000,
        n_threads = 0,
        game_version = "v0.111.0",
    ))]
    fn new(
        py: Python<'_>,
        n_envs: usize,
        character: &str,
        ascension: u8,
        seed_base: i64,
        n_threads: usize,
        game_version: &str,
    ) -> PyResult<Self> {
        if n_envs == 0 {
            return Err(PyValueError::new_err("n_envs must be >= 1"));
        }
        sts2_wire::emit::names::character_from_str(character).map_err(PyValueError::new_err)?;
        let gv = sts2_e2e::build::resolve(Some(game_version)).map_err(PyValueError::new_err)?;

        let eff_threads = if n_threads == 0 {
            thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
        } else {
            n_threads
        };

        // Match `ppo.e2e.factory.fill_chars()`: false for Ironclad unless `STS2_E2E_CHARS=1`
        // or `STS2_E2E_CHARACTER` names another character. (Non-Ironclad runs always encode
        // their character id & tokens in `sts2_e2e::tokens` regardless of this flag.)
        let env_char = std::env::var("STS2_E2E_CHARACTER").unwrap_or_default();
        let env_chars_on = std::env::var("STS2_E2E_CHARS").as_deref() == Ok("1");
        let chars_flag = env_chars_on
            || (!env_char.trim().is_empty() && !env_char.trim().eq_ignore_ascii_case("Ironclad"));

        let np_api = NumpyApi::import(py)?;

        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .thread_name(|i| format!("a10-vec-{i}"))
                .build()
                .map_err(|e| PyRuntimeError::new_err(format!("failed to build rayon pool: {e}")))?,
        );

        let n0 = n_envs / 2;
        let stride = n_envs as i64;
        let make_slots = |start: usize, end: usize| -> Vec<Slot> {
            (start..end)
                .map(|i| {
                    Slot::new(
                        character.to_owned(),
                        ascension,
                        game_version.to_owned(),
                        gv,
                        chars_flag,
                        seed_base + (i as i64),
                        stride,
                    )
                })
                .collect()
        };

        let g0 = GroupWorker::spawn(0, (0, n0), make_slots(0, n0), Arc::clone(&pool))
            .map_err(PyRuntimeError::new_err)?;
        let g1 = GroupWorker::spawn(1, (n0, n_envs), make_slots(n0, n_envs), pool)
            .map_err(PyRuntimeError::new_err)?;

        Ok(Self {
            n_envs,
            n_threads: eff_threads,
            groups: [g0, g1],
            np_api,
            closed: false,
        })
    }

    /// `[(0, n0), (n0, n_envs)]` where `n0 = n_envs // 2`.
    #[getter]
    fn group_env_ranges(&self) -> Vec<(usize, usize)> {
        vec![self.groups[0].range, self.groups[1].range]
    }

    #[getter]
    fn n_envs(&self) -> usize {
        self.n_envs
    }

    #[getter]
    fn n_threads(&self) -> usize {
        self.n_threads
    }

    #[getter]
    fn supports_pingpong(&self) -> bool {
        self.groups[0].size() > 0 && self.groups[1].size() > 0
    }

    /// Reset both half-groups in parallel on the Rayon pool, returning
    /// `((pack_dict_0, fb_0), (pack_dict_1, fb_1))`.
    fn reset_grouped<'py>(&mut self, py: Python<'py>) -> PyResult<PyObject> {
        self.ensure_open()?;
        if self.groups[0].in_flight || self.groups[1].in_flight {
            return Err(PyRuntimeError::new_err(
                "reset_grouped() called while a step group is still in flight",
            ));
        }

        for g in 0..2 {
            self.groups[g]
                .cmd_tx
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("worker channel closed"))?
                .send(GroupCmd::Reset)
                .map_err(|e| PyRuntimeError::new_err(format!("failed to send reset: {e}")))?;
        }

        let [g0, g1] = &mut self.groups;
        let (r0, r1) = py.allow_threads(|| {
            let o0 = g0
                .recv_mut()
                .map_err(|e| format!("group 0 coordinator disconnected: {e}"))?;
            let o1 = g1
                .recv_mut()
                .map_err(|e| format!("group 1 coordinator disconnected: {e}"))?;
            Ok::<_, String>((o0, o1))
        })
        .map_err(PyRuntimeError::new_err)?;

        let out0 = r0.map_err(PyRuntimeError::new_err)?;
        let out1 = r1.map_err(PyRuntimeError::new_err)?;

        let (p0, fb0) = match out0 {
            GroupOut::Reset { packed, fb } => (packed, fb),
            _ => return Err(PyRuntimeError::new_err("unexpected response to reset (g0)")),
        };
        let (p1, fb1) = match out1 {
            GroupOut::Reset { packed, fb } => (packed, fb),
            _ => return Err(PyRuntimeError::new_err("unexpected response to reset (g1)")),
        };

        let d0 = self.np_api.packed_to_pydict(py, &p0)?;
        let f0 = self
            .np_api
            .arr_2d(py, &fb0, p0.b, FEEDBACK_DIM, &self.np_api.dt_f32)?;
        let d1 = self.np_api.packed_to_pydict(py, &p1)?;
        let f1 = self
            .np_api
            .arr_2d(py, &fb1, p1.b, FEEDBACK_DIM, &self.np_api.dt_f32)?;

        Ok(((d0, f0), (d1, f1))
            .into_pyobject(py)?
            .into_any()
            .unbind())
    }

    /// Non-blocking dispatch of stepping + tokenization + zero-padding packing for `group`
    /// (`0` or `1`). Returns immediately (`< 50 us`), holding ZERO GIL during execution.
    fn submit_step_group(
        &mut self,
        py: Python<'_>,
        group: usize,
        actions: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        self.ensure_open()?;
        if group >= 2 {
            return Err(PyValueError::new_err(format!(
                "group must be 0 or 1, got {group}"
            )));
        }
        if self.groups[group].in_flight {
            return Err(PyRuntimeError::new_err(format!(
                "group {group} already has a step in flight; call wait_step_group({group}) first"
            )));
        }

        let acts = extract_actions(py, actions)?;
        let expected = self.groups[group].size();
        if acts.len() != expected {
            return Err(PyValueError::new_err(format!(
                "group {group} expected {expected} actions, got {}",
                acts.len()
            )));
        }

        self.groups[group]
            .cmd_tx
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("worker channel closed"))?
            .send(GroupCmd::Step(acts))
            .map_err(|e| PyRuntimeError::new_err(format!("failed to submit step: {e}")))?;
        self.groups[group].in_flight = true;
        Ok(())
    }

    /// Block (releasing the GIL!) until `group` completes, then return
    /// `(pack_dict, rewards, dones, fb, aux_tgt, episodes)`.
    fn wait_step_group<'py>(&mut self, py: Python<'py>, group: usize) -> PyResult<PyObject> {
        self.ensure_open()?;
        if group >= 2 {
            return Err(PyValueError::new_err(format!(
                "group must be 0 or 1, got {group}"
            )));
        }
        if !self.groups[group].in_flight {
            return Err(PyRuntimeError::new_err(format!(
                "wait_step_group({group}) called with no step in flight"
            )));
        }

        let g = &mut self.groups[group];
        let recv_res = py.allow_threads(|| {
            g.recv_mut()
                .map_err(|e| format!("group {group} coordinator disconnected: {e}"))
        });
        g.in_flight = false;

        let out = recv_res
            .map_err(PyRuntimeError::new_err)?
            .map_err(PyRuntimeError::new_err)?;
        match out {
            GroupOut::Step {
                packed,
                rewards,
                dones,
                fb,
                aux_tgt,
                episodes,
            } => self.step_tuple(py, &packed, &rewards, &dones, &fb, &aux_tgt, &episodes),
            _ => Err(PyRuntimeError::new_err("unexpected response to step")),
        }
    }

    /// Synchronous convenience: step both half-groups in parallel on the Rayon pool
    /// and return combined `(pack_dict, rewards, dones, fb, aux_tgt, episodes)`.
    fn step_all<'py>(&mut self, py: Python<'py>, actions: &Bound<'_, PyAny>) -> PyResult<PyObject> {
        self.ensure_open()?;
        if self.groups[0].in_flight || self.groups[1].in_flight {
            return Err(PyRuntimeError::new_err(
                "step_all() called while a step group is already in flight",
            ));
        }

        let acts = extract_actions(py, actions)?;
        if acts.len() != self.n_envs {
            return Err(PyValueError::new_err(format!(
                "step_all expected {} actions, got {}",
                self.n_envs,
                acts.len()
            )));
        }

        let n0 = self.groups[0].size();
        let a0 = acts[..n0].to_vec();
        let a1 = acts[n0..].to_vec();

        self.groups[0]
            .cmd_tx
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("group 0 channel closed"))?
            .send(GroupCmd::Step(a0))
            .map_err(|e| PyRuntimeError::new_err(format!("failed to submit g0: {e}")))?;
        self.groups[1]
            .cmd_tx
            .as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("group 1 channel closed"))?
            .send(GroupCmd::Step(a1))
            .map_err(|e| PyRuntimeError::new_err(format!("failed to submit g1: {e}")))?;

        let [g0, g1] = &mut self.groups;
        let merged = py.allow_threads(|| -> Result<GroupOut, String> {
            let o0 = g0
                .recv_mut()
                .map_err(|e| format!("group 0 coordinator disconnected: {e}"))??;
            let o1 = g1
                .recv_mut()
                .map_err(|e| format!("group 1 coordinator disconnected: {e}"))??;
            match (o0, o1) {
                (
                    GroupOut::Step {
                        packed: p0,
                        rewards: mut r0,
                        dones: mut d0,
                        fb: mut f0,
                        aux_tgt: mut x0,
                        episodes: mut e0,
                    },
                    GroupOut::Step {
                        packed: p1,
                        rewards: r1,
                        dones: d1,
                        fb: f1,
                        aux_tgt: x1,
                        episodes: e1,
                    },
                ) => {
                    let packed = PackedBatch::concat(p0, p1);
                    r0.extend_from_slice(&r1);
                    d0.extend_from_slice(&d1);
                    f0.extend_from_slice(&f1);
                    x0.extend_from_slice(&x1);
                    e0.extend(e1);
                    Ok(GroupOut::Step {
                        packed,
                        rewards: r0,
                        dones: d0,
                        fb: f0,
                        aux_tgt: x0,
                        episodes: e0,
                    })
                }
                _ => Err("unexpected response to step_all".to_owned()),
            }
        })
        .map_err(PyRuntimeError::new_err)?;

        match merged {
            GroupOut::Step {
                packed,
                rewards,
                dones,
                fb,
                aux_tgt,
                episodes,
            } => self.step_tuple(py, &packed, &rewards, &dones, &fb, &aux_tgt, &episodes),
            _ => unreachable!(),
        }
    }

    /// Cleanly shut down background coordinator threads and release resources (idempotent).
    fn close(&mut self, py: Python<'_>) {
        if !self.closed {
            py.allow_threads(|| {
                self.groups[0].shutdown();
                self.groups[1].shutdown();
            });
            self.closed = true;
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "AsyncPackedVecEnv(n_envs={}, n_threads={}, ranges={:?}, closed={})",
            self.n_envs,
            self.n_threads,
            [self.groups[0].range, self.groups[1].range],
            self.closed
        )
    }
}

#[pymodule]
fn a10_rs_vec(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Keep compile-time Send check wired.
    let _ = _check_slot_send;
    // Match sts2-py init: keep mimalloc pages committed & install all card/relic/potion registries
    // before any worker thread builds a RunManager.
    mimalloc_never_purge();
    sts2_e2e::env::ensure_engine_installed();

    m.add_class::<AsyncPackedVecEnv>()?;
    Ok(())
}
