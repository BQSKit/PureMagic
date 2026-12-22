use clap::Args;
use colored::Colorize;
use std::time::{Duration, Instant};

use indexmap::IndexMap;

/// CLI arguments shared between `puremagic` and `circuit_stats`, flattened into
/// each binary's own `Args` via `#[command(flatten)]` so the flag names,
/// defaults, and types can't drift between the two independently again.
#[derive(Args, Debug, Clone)]
pub(crate) struct CommonArgs {
    /// Name of file containing input circuit, in `.trans` format (required).
    #[arg(short, long = "circuit")]
    pub(crate) circuit_fname: String,
    /// Random seed for reproducible results.
    #[arg(short, long, default_value = "29")]
    pub(crate) rseed: u64,
    /// Lambda parameter for the exponential distribution of magic-state
    /// cultivation cycles (magic states produced per magic qubit per lcycle).
    /// 1/lambda = 37.24 lcycles: the mean patch occupancy per *accepted* state
    /// for Gidney et al.'s d1=5 d2=15 p=1e-3 cultivation at gap cutoff G=104,
    /// expressed at d=17 (one lcycle = d rounds, a cultivation round counted
    /// as one surface code round, as Gidney et al. count them). Obtained by
    /// running the full-restart retry model over the 25-round per-round
    /// survival curve in data/cultivation/survival_d5.csv -- from re-running
    /// the cultivation paper's own sampler, and including the rounds a patch
    /// waits for the complementary gap -- with that protocol's G=104
    /// acceptance of 1.1140%, sampled with the paper's own decoder into
    /// data/cultivation/stats_r2.csv. data_processing/cultivation_model.py
    /// derives it, and the value for other distances, cutoffs and for
    /// uniform-timestep accounting.
    ///
    /// Supersedes 0.0387396 (25.81 lcycles), which modelled four parallel
    /// cultivation starts in a patch, on a survival curve transcribed by eye
    /// from Figure 15 and an acceptance of about 1%. This default models one
    /// start per patch. data_processing/parallel_cultivation.py gives the
    /// parallel-start alternatives.
    #[arg(short, long, default_value = "0.0268536")]
    pub(crate) magic_state_lambda: f64,
    /// Fixed per-attempt cultivation cost, in lcycles, added to every draw.
    /// Models the length of the attempt that finally succeeds: every delivered
    /// state costs at least one full attempt, which a memoryless exponential
    /// does not capture. The exponential component is rescaled so the total
    /// mean stays 1/`magic_state_lambda`, making a floor sweep a pure shape
    /// change at fixed mean. The default is one 25-round attempt at d=17,
    /// 25/17 lcycles, which fits the exact renewal distribution to within 1.1%
    /// in CDF, and keeps draws from rounding to zero. 0 gives the memoryless
    /// model, and is needed when lambda is set so high that the mean falls
    /// below one attempt.
    #[arg(long, default_value = "1.4706")]
    pub(crate) cultivation_floor: f64,
    /// Disable T gate failures (every T gate succeeds on first attempt).
    #[arg(short = 'F', long)]
    pub(crate) no_t_failures: bool,
    /// Number of ancilla rows between data patches (magic routing only).
    #[arg(short, long, default_value = "1")]
    pub(crate) ancilla_rows: usize,
}

/// Prints a `<name> - Git branch: ... | Commit: ... | Built: ...` startup
/// banner and returns it, since some callers (`puremagic`) persist it into an
/// output file's header. The commit SHA is sliced to at most 8 characters
/// rather than a fixed `[0..8]`, since it isn't guaranteed to be that long.
pub(crate) fn print_banner(name: &str) -> String {
    let git_sha = env!("VERGEN_GIT_SHA");
    let short_sha = &git_sha[..git_sha.len().min(8)];
    let hdr = format!(
        "{name} - Git branch: {} | Commit: {} | Built: {}",
        env!("VERGEN_GIT_BRANCH"),
        short_sha,
        env!("VERGEN_BUILD_TIMESTAMP")
    );
    println!("{hdr}");
    hdr
}

/// RAII timer that prints elapsed wall-clock time on drop.
pub(crate) struct Timer {
    name: String,
    start: Instant,
}

impl Timer {
    pub(crate) fn new(name: &str) -> Self {
        Timer { name: name.to_string(), start: Instant::now() }
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        println!(
            "{}",
            format!("Timing: {} took {:.2} s", self.name, self.start.elapsed().as_secs_f64())
                .cyan()
        );
    }
}

/// Creates a [`Timer`] scoped to the enclosing function.
#[macro_export]
macro_rules! fn_timer {
    () => {{
        fn f() {}
        fn type_name_of<T>(_: T) -> &'static str {
            std::any::type_name::<T>()
        }
        let full_name = type_name_of(f);
        let name = &full_name[..full_name.len() - 3];
        let short_name = name.split("::").skip(2).collect::<Vec<_>>().join("::");
        $crate::utils::Timer::new(&short_name)
    }};
    ($custom_name:expr) => {{ $crate::utils::Timer::new($custom_name) }};
}

/// Scheduler trace logging (`puremagic`'s `--log-scheduler`). Compiled out entirely in
/// release builds -- the logger `Scheduler::new` installs still creates the
/// `.sched_trace` file in release, it just stays empty, since these call sites never
/// exist in that profile to write anything to it.
#[macro_export]
macro_rules! debug_sched {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        log::debug!($($arg)*);
    };
}

/// See [`debug_sched`].
#[macro_export]
macro_rules! info_sched {
    ($($arg:tt)*) => {
        #[cfg(debug_assertions)]
        log::info!($($arg)*);
    };
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
struct AccumTimer {
    start_time: Option<Instant>,
    tot_elapsed: Duration,
    max_interval: Duration,
    n_intervals: usize,
}

#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
impl AccumTimer {
    fn new() -> Self {
        AccumTimer {
            start_time: None,
            tot_elapsed: Duration::ZERO,
            max_interval: Duration::ZERO,
            n_intervals: 0,
        }
    }

    fn start(&mut self) {
        self.start_time = Some(Instant::now());
    }

    fn stop(&mut self) {
        if let Some(start) = self.start_time.take() {
            let elapsed = start.elapsed();
            self.tot_elapsed += elapsed;
            if elapsed > self.max_interval {
                self.max_interval = elapsed;
            }
            self.n_intervals += 1;
        }
    }
}

/// A collection of named accumulated timers; summary is printed on drop.
pub(crate) struct AccumTimers {
    timers: IndexMap<String, AccumTimer>,
}

impl AccumTimers {
    pub(crate) fn new() -> Self {
        AccumTimers { timers: IndexMap::new() }
    }

    /// Returns the index for `name`, registering it if not already present.
    pub(crate) fn add_or_get(&mut self, name: &'static str) -> usize {
        if let Some(idx) = self.timers.get_index_of(name) {
            idx
        } else {
            self.timers.insert(name.to_string(), AccumTimer::new());
            self.timers.len() - 1
        }
    }

    /// A no-op without the `diagnostics` feature, so a timing build reads no
    /// clock here.
    #[inline]
    pub(crate) fn start(&mut self, _idx: usize) {
        #[cfg(feature = "diagnostics")]
        if let Some((_, t)) = self.timers.get_index_mut(_idx) {
            t.start();
        }
    }

    #[inline]
    pub(crate) fn stop(&mut self, _idx: usize) {
        #[cfg(feature = "diagnostics")]
        if let Some((_, t)) = self.timers.get_index_mut(_idx) {
            t.stop();
        }
    }
}

impl Default for AccumTimers {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AccumTimers {
    fn drop(&mut self) {
        if self.timers.is_empty() {
            return;
        }
        let format_dur = |d: Duration| -> String {
            let secs = d.as_secs_f64();
            if secs >= 1.0 {
                format!("{:.2} s", secs)
            } else if secs >= 0.001 {
                format!("{:.1} ms", secs * 1_000.0)
            } else {
                format!("{:.2} μs", secs * 1_000_000.0)
            }
        };
        println!("{}", "Accumulated timings (ms):".cyan());
        for (name, t) in &self.timers {
            if t.n_intervals == 0 {
                continue;
            }
            let avg = t.tot_elapsed / t.n_intervals as u32;
            println!(
                "{}",
                format!(
                    "  {:<25} total: {:>10}  avg: {:>10}  max: {:>10}  calls: {}",
                    name,
                    format_dur(t.tot_elapsed),
                    format_dur(avg),
                    format_dur(t.max_interval),
                    t.n_intervals,
                )
                .cyan()
            );
        }
    }
}

pub(crate) struct AccumTimerGuard {
    pub timers: *mut AccumTimers,
    pub idx: usize,
}

impl Drop for AccumTimerGuard {
    fn drop(&mut self) {
        // SAFETY: `AccumTimers` always outlives this guard.
        unsafe {
            (*self.timers).stop(self.idx);
        }
    }
}

/// Starts an accumulated timer for the enclosing function; stops it on drop.
/// The returned guard **must be bound to a named variable** (e.g. `_timer`).
#[macro_export]
macro_rules! accum_start {
    ($timers:expr) => {{
        fn f() {}
        fn type_name_of<T>(_: T) -> &'static str {
            std::any::type_name::<T>()
        }
        let full_name = type_name_of(f);
        let fn_name: &'static str = {
            let trimmed = match full_name.strip_suffix("::f") {
                Some(s) => s,
                None => full_name,
            };
            match trimmed.rfind("::") {
                Some(pos) => &full_name[pos + 2..full_name.len() - 3],
                None => trimmed,
            }
        };
        static IDX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let idx = *IDX.get_or_init(|| $timers.add_or_get(fn_name));
        $timers.start(idx);
        $crate::utils::AccumTimerGuard { timers: &mut $timers as *mut _, idx }
    }};
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn accum_timers_new_is_empty() {
        let timers = AccumTimers::new();
        assert!(timers.timers.is_empty());
    }

    #[test]
    fn add_or_get_returns_zero_for_first_entry() {
        let mut timers = AccumTimers::new();
        let idx = timers.add_or_get("alpha");
        assert_eq!(idx, 0);
    }

    #[test]
    fn add_or_get_returns_sequential_indices() {
        let mut timers = AccumTimers::new();
        let i0 = timers.add_or_get("first");
        let i1 = timers.add_or_get("second");
        let i2 = timers.add_or_get("third");
        assert_eq!(i0, 0);
        assert_eq!(i1, 1);
        assert_eq!(i2, 2);
    }

    #[test]
    fn add_or_get_idempotent_for_same_name() {
        let mut timers = AccumTimers::new();
        let i0 = timers.add_or_get("same");
        let i1 = timers.add_or_get("same");
        assert_eq!(i0, i1);
        assert_eq!(timers.timers.len(), 1);
    }

    #[test]
    #[cfg(feature = "diagnostics")]
    fn start_stop_does_not_panic() {
        let mut timers = AccumTimers::new();
        let idx = timers.add_or_get("t");
        timers.start(idx);
        std::thread::sleep(Duration::from_millis(1));
        timers.stop(idx);
        let (_, t) = timers.timers.get_index(idx).unwrap();
        assert_eq!(t.n_intervals, 1);
        assert!(t.tot_elapsed > Duration::ZERO);
    }

    #[test]
    fn stop_without_start_is_noop() {
        let mut timers = AccumTimers::new();
        let idx = timers.add_or_get("t");
        timers.stop(idx);
        let (_, t) = timers.timers.get_index(idx).unwrap();
        assert_eq!(t.n_intervals, 0);
    }

    #[test]
    fn start_stop_out_of_bounds_index_is_noop() {
        let mut timers = AccumTimers::new();
        timers.start(999);
        timers.stop(999);
    }

    #[test]
    #[cfg(feature = "diagnostics")]
    fn multiple_start_stop_accumulates() {
        let mut timers = AccumTimers::new();
        let idx = timers.add_or_get("multi");
        for _ in 0..3 {
            timers.start(idx);
            std::thread::sleep(Duration::from_millis(1));
            timers.stop(idx);
        }
        let (_, t) = timers.timers.get_index(idx).unwrap();
        assert_eq!(t.n_intervals, 3);
    }

    #[test]
    fn default_is_empty() {
        let timers = AccumTimers::default();
        assert!(timers.timers.is_empty());
    }

    #[test]
    fn timer_new_does_not_panic() {
        let _t = Timer::new("test_timer");
    }

    #[test]
    fn accum_timer_guard_stops_on_drop() {
        let mut timers = AccumTimers::default();
        let idx = timers.add_or_get("guard_test");
        timers.start(idx);
        timers.stop(idx);
    }

    #[test]
    fn add_or_get_same_name_always_returns_same_index() {
        let mut timers = AccumTimers::default();
        let i1 = timers.add_or_get("alpha");
        let i2 = timers.add_or_get("beta");
        let i3 = timers.add_or_get("alpha");
        assert_ne!(i1, i2);
        assert_eq!(i1, i3);
    }

    #[test]
    fn start_stop_valid_index_does_not_panic() {
        let mut timers = AccumTimers::default();
        let idx = timers.add_or_get("t1");
        timers.start(idx);
        timers.stop(idx);
        timers.start(idx);
        timers.stop(idx);
    }

    #[test]
    fn multiple_timers_do_not_interfere() {
        let _t1 = Timer::new("timer_a");
        let _t2 = Timer::new("timer_b");
        // Both drop here — should not panic.
    }
}

/// Membership in a list of node ids: a linear scan for a short list, and a binary
/// search over a sorted copy for a long one, where a scan per query would make
/// the caller's loop quadratic in the list's length.
pub(crate) struct IdSet<'a> {
    ids: &'a [u16],
    sorted: Vec<u16>,
}

impl<'a> IdSet<'a> {
    const LINEAR_MAX: usize = 16;

    pub(crate) fn new(ids: &'a [u16]) -> Self {
        let sorted = if ids.len() > Self::LINEAR_MAX {
            let mut v = ids.to_vec();
            v.sort_unstable();
            v
        } else {
            Vec::new()
        };
        IdSet { ids, sorted }
    }

    #[inline]
    pub(crate) fn contains(&self, id: u16) -> bool {
        if self.ids.len() > Self::LINEAR_MAX {
            self.sorted.binary_search(&id).is_ok()
        } else {
            self.ids.contains(&id)
        }
    }
}
