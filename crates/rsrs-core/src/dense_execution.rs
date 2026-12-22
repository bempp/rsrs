//! Experimental scoped dense backend selection and calibrated level profiles.

#[cfg(any(test, feature = "faer-parallel"))]
fn inner_budget(pool: usize, jobs: usize, work: usize, maximum: usize) -> usize {
    maximum.max(1).min((pool / jobs.max(1)).max(1)).min((work / 1_000_000).max(1))
}

#[cfg(feature = "faer-parallel")]
static CALLS: [std::sync::atomic::AtomicUsize; 65] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 65];

pub fn calls_by_inner_threads() -> Vec<(usize, usize)> {
    #[cfg(feature = "faer-parallel")]
    {
        use std::sync::atomic::Ordering;
        CALLS.iter().enumerate().filter_map(|(threads, count)| {
            let calls = count.load(Ordering::Relaxed);
            (calls > 0).then_some((threads, calls))
        }).collect()
    }
    #[cfg(not(feature = "faer-parallel"))]
    { Vec::new() }
}

#[cfg(feature = "faer-parallel")]
mod selection {
    use serde::Deserialize;
    use std::{collections::HashMap, sync::OnceLock};

    #[derive(Clone, Copy, Debug, Deserialize)]
    #[serde(rename_all = "lowercase")]
    pub enum Backend { Lapack, Mixed, Faer }

    #[derive(Clone, Copy, Debug, Deserialize)]
    pub struct Policy {
        pub backend: Backend,
        pub max_inner_threads: usize,
        pub adaptive: bool,
        #[serde(default)]
        pub faer_cholesky: bool,
    }

    #[derive(Deserialize)]
    pub struct Settings {
        pub schema_version: usize,
        pub default: Policy,
        pub levels: HashMap<usize, Policy>,
        #[serde(default)]
        pub applications: HashMap<String, Policy>,
    }

    impl Settings {
        pub fn validate(&self) -> Result<(), String> {
            if self.schema_version != 1 {
                return Err("unsupported scheduling profile schema".into());
            }
            if std::iter::once(&self.default).chain(self.levels.values()).chain(self.applications.values())
                .any(|policy| policy.max_inner_threads == 0)
            {
                return Err("inner thread counts must be positive".into());
            }
            Ok(())
        }

        pub fn for_application(&self, inverse: bool, rhs: usize) -> Policy {
            let action = if inverse { "inverse" } else { "forward" };
            self.applications.get(&format!("{action}_{rhs}"))
                .or_else(|| self.applications.get(action))
                .copied().unwrap_or(self.default)
        }

        pub fn for_level(&self, level: usize) -> Policy {
            self.levels.get(&level).copied().unwrap_or(self.default)
        }
    }

    pub fn settings() -> &'static Settings {
        static SETTINGS: OnceLock<Settings> = OnceLock::new();
        SETTINGS.get_or_init(|| {
            let result = if let Ok(path) = std::env::var("RSRS_EXPERIMENT_SCHEDULING_PROFILE") {
                let json = std::fs::read_to_string(path).expect("cannot read scheduling profile");
                serde_json::from_str::<Settings>(&json).expect("invalid scheduling profile")
            } else {
                let choice = std::env::var("RSRS_EXPERIMENT_DENSE_POLICY").unwrap_or_else(|_| "lapack".into());
                let backend = serde_json::from_value(serde_json::Value::String(choice)).expect("invalid dense backend");
                let maximum = std::env::var("RSRS_EXPERIMENT_INNER_THREADS").unwrap_or_else(|_| "1".into())
                    .parse::<usize>().expect("inner threads must be an integer");
                let adaptive = std::env::var("RSRS_EXPERIMENT_ADAPTIVE").as_deref() == Ok("1");
                Settings { schema_version: 1, default: Policy {
                    backend, max_inner_threads: maximum, adaptive, faer_cholesky: false,
                }, levels: HashMap::new(), applications: HashMap::new() }
            };
            result.validate().expect("invalid dense scheduling settings");
            result
        })
    }
}

pub fn configuration_for_level(level: usize) -> String {
    #[cfg(feature = "faer-parallel")]
    {
        let p = selection::settings().for_level(level);
        format!("backend={:?} maximum_inner_threads={} adaptive={}",
            p.backend, p.max_inner_threads, p.adaptive)
    }
    #[cfg(not(feature = "faer-parallel"))]
    { let _ = level; "backend=lapack maximum_inner_threads=1".into() }
}

pub fn scope<R>(jobs: usize, work: usize, operation: impl FnOnce() -> R) -> R {
    scope_at_level(0, jobs, work, operation)
}

pub fn scope_at_level<R>(level: usize, jobs: usize, work: usize, operation: impl FnOnce() -> R) -> R {
    #[cfg(feature = "faer-parallel")]
    {
        let p = selection::settings().for_level(level);
        execute(p, jobs, work, operation)
    }
    #[cfg(not(feature = "faer-parallel"))]
    { let _ = (level, jobs, work); operation() }
}

pub fn scope_application<R>(inverse: bool, rhs: usize, jobs: usize, work: usize, operation: impl FnOnce() -> R) -> R {
    #[cfg(feature = "faer-parallel")]
    {
        execute(selection::settings().for_application(inverse, rhs), jobs, work, operation)
    }
    #[cfg(not(feature = "faer-parallel"))]
    { let _ = (inverse, rhs, jobs, work); operation() }
}

#[cfg(feature = "faer-parallel")]
fn execute<R>(p: selection::Policy, jobs: usize, work: usize, operation: impl FnOnce() -> R) -> R {
        use rlst::dense::backend::{DenseBackend, DenseBackendPolicy, with_dense_backend_policy};
        use std::num::NonZeroUsize;
        let mut policy = DenseBackendPolicy::uniform(DenseBackend::Lapack);
        match p.backend {
            selection::Backend::Faer => policy = DenseBackendPolicy::uniform(DenseBackend::Faer),
            selection::Backend::Mixed => {
                policy.gemm = DenseBackend::Faer;
                policy.gram = DenseBackend::Faer;
                policy.lu = DenseBackend::Faer;
                policy.triangular_solve = DenseBackend::Faer;
            }
            selection::Backend::Lapack => {}
        }
        if p.faer_cholesky { policy.cholesky = DenseBackend::Faer; }
        let threads = if p.adaptive {
            inner_budget(rayon::current_num_threads(), jobs, work, p.max_inner_threads)
        } else { 1 };
        CALLS[threads.min(64)].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        with_dense_backend_policy(policy, || {
            rlst::threading::with_faer_threads(NonZeroUsize::new(threads).unwrap(), operation)
        })
}

#[cfg(test)]
mod tests {
    use super::inner_budget;

    #[test]
    fn inner_threads_fit_outer_job_capacity() {
        for pool in [1, 2, 4, 6, 12] {
            for jobs in 1..=pool {
                let inner = inner_budget(pool, jobs, 100_000_000, 12);
                assert!(inner >= 1 && inner * jobs <= pool);
            }
        }
    }

    #[test]
    fn small_work_stays_serial() {
        assert_eq!(inner_budget(12, 1, 100_000, 12), 1);
        assert_eq!(inner_budget(12, 2, 100_000_000, 12), 6);
        assert_eq!(inner_budget(12, 2, 2_000_000, 12), 2);
    }

    #[cfg(feature = "faer-parallel")]
    #[test]
    fn level_profile_selects_overrides_and_default() {
        use super::selection::{Backend, Settings};
        let settings: Settings = serde_json::from_str(r#"{
          "schema_version":1,
          "default":{"backend":"lapack","max_inner_threads":1,"adaptive":false},
          "levels":{"4":{"backend":"faer","max_inner_threads":1,"adaptive":false},
                    "3":{"backend":"mixed","max_inner_threads":4,"adaptive":true}}
        }"#).unwrap();
        settings.validate().unwrap();
        assert!(matches!(settings.for_level(4).backend, Backend::Faer));
        assert!(matches!(settings.for_level(3).backend, Backend::Mixed));
        assert_eq!(settings.for_level(3).max_inner_threads, 4);
        assert!(matches!(settings.for_level(1).backend, Backend::Lapack));
    }

    #[cfg(feature = "faer-parallel")]
    #[test]
    fn level_profile_rejects_zero_thread_counts() {
        use super::selection::Settings;
        let settings: Settings = serde_json::from_str(r#"{
          "schema_version":1,
          "default":{"backend":"lapack","max_inner_threads":0,"adaptive":false},
          "levels":{}
        }"#).unwrap();
        assert!(settings.validate().is_err());
    }
    #[cfg(feature = "faer-parallel")]
    #[test]
    fn application_choices_are_independent_of_factorisation_levels() {
        use super::selection::{Backend, Settings};
        let settings: Settings = serde_json::from_str(r#"{
          "schema_version":1,
          "default":{"backend":"lapack","max_inner_threads":1,"adaptive":false},
          "levels":{"3":{"backend":"mixed","max_inner_threads":4,"adaptive":true}},
          "applications":{
            "forward_6":{"backend":"faer","max_inner_threads":2,"adaptive":true},
            "inverse":{"backend":"mixed","max_inner_threads":1,"adaptive":false,"faer_cholesky":true}
          }
        }"#).unwrap();
        settings.validate().unwrap();
        assert!(matches!(settings.for_application(false, 6).backend, Backend::Faer));
        assert!(matches!(settings.for_application(false, 1).backend, Backend::Lapack));
        assert!(settings.for_application(true, 1).faer_cholesky);
        assert_eq!(settings.for_level(3).max_inner_threads, 4);
    }

}
