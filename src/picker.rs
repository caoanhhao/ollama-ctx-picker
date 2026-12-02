//! Tier (model variant) selection and per-session sticky state (pure, no I/O).
//! Owned by the "core" sub-session.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// One variant of a family, e.g. `saluki130k` with 130000 tokens of context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tier {
    pub name: String,
    pub ctx: u64,
}

/// Selection result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    /// Index into the tiers slice.
    pub idx: usize,
    /// `true` when even the largest tier is within headroom (sent there anyway).
    pub overflow: bool,
}

/// Selection policy.
#[derive(Debug, Clone, Copy)]
pub struct Policy {
    /// Fraction of a variant's context reserved; need above `ctx * (1 - headroom)` triggers upgrade.
    pub headroom: f64,
    /// Downgrade to a smaller tier only when need <= smaller.ctx * downgrade_ratio.
    /// `None` disables downgrades (single-model mode: sticky until idle timeout).
    pub downgrade_ratio: Option<f64>,
}

/// Chooses a tier for `need` tokens given the currently used tier (if any).
///
/// - No current tier: smallest tier with `need <= ctx * (1 - headroom)`, else the largest (overflow).
/// - Current tier still has headroom: stay, unless downgrades are enabled and the smallest
///   fitting tier is smaller and `need <= that.ctx * downgrade_ratio`.
/// - Current tier within headroom of its context: move to the smallest fitting tier (upgrade).
///
/// `tiers` is sorted by `ctx` ascending and non-empty.
pub fn pick_tier(tiers: &[Tier], current: Option<usize>, need: u64, policy: Policy) -> Pick {
    let last = tiers.len().saturating_sub(1);
    let fits = |t: &Tier| within(need, t.ctx, 1.0 - policy.headroom);
    let smallest_fit = tiers.iter().position(fits);
    let fresh = Pick {
        idx: smallest_fit.unwrap_or(last),
        overflow: smallest_fit.is_none(),
    };
    let Some(cur) = current.filter(|&c| c < tiers.len()) else {
        return fresh;
    };
    if !fits(&tiers[cur]) {
        // Within headroom of the current context: upgrade (or overflow to the largest).
        return fresh;
    }
    match (smallest_fit, policy.downgrade_ratio) {
        (Some(want), Some(ratio)) if want < cur && within(need, tiers[want].ctx, ratio) => Pick {
            idx: want,
            overflow: false,
        },
        _ => Pick {
            idx: cur,
            overflow: false,
        },
    }
}

/// `need <= ctx * ratio`, tolerant of float noise (e.g. `100000 * (1 - 0.1)` is
/// `90000.00000000001`-ish): the limit is rounded down after a tiny epsilon.
fn within(need: u64, ctx: u64, ratio: f64) -> bool {
    let limit = ctx as f64 * ratio + 1e-6;
    limit >= 0.0 && need <= limit.floor() as u64
}

/// Sticky tier memory keyed by session (or by family in single-model mode).
/// Stores the tier *name* so a refreshed tier list does not shift indices.
#[derive(Debug, Default)]
pub struct TierMemory {
    /// key -> (tier name, last used).
    entries: HashMap<String, (String, Instant)>,
}

impl TierMemory {
    /// Max remembered keys; the least recently used one is evicted beyond this.
    pub const CAPACITY: usize = 1000;

    /// Empty memory.
    pub fn new() -> Self {
        Self::default()
    }

    /// Index in `tiers` of the remembered tier for `key`, if any, it still exists, and it was
    /// used within `idle` (when `idle` is `Some`).
    pub fn current(
        &self,
        key: &str,
        tiers: &[Tier],
        now: Instant,
        idle: Option<Duration>,
    ) -> Option<usize> {
        let (name, last) = self.entries.get(key)?;
        if idle.is_some_and(|idle| now.saturating_duration_since(*last) > idle) {
            return None;
        }
        tiers.iter().position(|t| &t.name == name)
    }

    /// Records `name` as the tier for `key` at `now`. Returns the previously remembered name
    /// if it differs (single-model mode unloads it).
    pub fn set(&mut self, key: &str, name: &str, now: Instant) -> Option<String> {
        let previous = self.entries.insert(key.to_owned(), (name.to_owned(), now));
        if self.entries.len() > Self::CAPACITY {
            // O(n) scan is fine for a thousand entries.
            let oldest = self
                .entries
                .iter()
                .filter(|(k, _)| k.as_str() != key)
                .min_by_key(|(_, (_, at))| *at);
            if let Some(oldest) = oldest.map(|(k, _)| k.clone()) {
                self.entries.remove(&oldest);
            }
        }
        previous.map(|(prev, _)| prev).filter(|prev| prev != name)
    }

    /// Remembered tier name for `key` regardless of age (for `/v1/models` reporting).
    pub fn get(&self, key: &str) -> Option<&str> {
        self.entries.get(key).map(|(name, _)| name.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiers() -> Vec<Tier> {
        [("s100k", 100_000), ("s130k", 130_000), ("s200k", 200_000)]
            .into_iter()
            .map(|(name, ctx)| Tier {
                name: name.to_owned(),
                ctx,
            })
            .collect()
    }

    const SESSION: Policy = Policy {
        headroom: 0.10,
        downgrade_ratio: Some(0.6),
    };
    const SINGLE: Policy = Policy {
        headroom: 0.10,
        downgrade_ratio: None,
    };

    fn pick(current: Option<usize>, need: u64, policy: Policy) -> Pick {
        pick_tier(&tiers(), current, need, policy)
    }

    #[test]
    fn fresh_pick_is_smallest_fitting() {
        assert_eq!(
            pick(None, 1_000, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        assert_eq!(
            pick(None, 90_000, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        assert_eq!(
            pick(None, 90_001, SESSION),
            Pick {
                idx: 1,
                overflow: false
            }
        );
        assert_eq!(
            pick(None, 117_001, SESSION),
            Pick {
                idx: 2,
                overflow: false
            }
        );
        // Out-of-range remembered index behaves like a fresh pick.
        assert_eq!(
            pick(Some(7), 1_000, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
    }

    #[test]
    fn stays_below_headroom_and_upgrades_when_crossing() {
        assert_eq!(
            pick(Some(0), 89_999, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(0), 90_000, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(0), 90_001, SESSION),
            Pick {
                idx: 1,
                overflow: false
            }
        );
        // Skips tiers that would not fit either.
        assert_eq!(
            pick(Some(0), 150_000, SESSION),
            Pick {
                idx: 2,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(1), 117_000, SINGLE),
            Pick {
                idx: 1,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(1), 117_001, SINGLE),
            Pick {
                idx: 2,
                overflow: false
            }
        );
    }

    #[test]
    fn overflow_goes_to_largest() {
        assert_eq!(
            pick(None, 180_001, SESSION),
            Pick {
                idx: 2,
                overflow: true
            }
        );
        assert_eq!(
            pick(Some(0), 500_000, SESSION),
            Pick {
                idx: 2,
                overflow: true
            }
        );
        assert_eq!(
            pick(Some(2), 180_001, SINGLE),
            Pick {
                idx: 2,
                overflow: true
            }
        );
        assert_eq!(
            pick(Some(2), 180_000, SINGLE),
            Pick {
                idx: 2,
                overflow: false
            }
        );
    }

    #[test]
    fn downgrade_only_below_ratio() {
        // 0.6 * 100k = 60k.
        assert_eq!(
            pick(Some(2), 60_001, SESSION),
            Pick {
                idx: 2,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(2), 60_000, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        // 0.6 * 130k = 78k, but the smallest fitting tier (100k) is the downgrade target.
        assert_eq!(
            pick(Some(2), 78_000, SESSION),
            Pick {
                idx: 2,
                overflow: false
            }
        );
    }

    #[test]
    fn no_downgrade_when_disabled() {
        assert_eq!(
            pick(Some(2), 10, SINGLE),
            Pick {
                idx: 2,
                overflow: false
            }
        );
        assert_eq!(
            pick(Some(1), 10, SINGLE),
            Pick {
                idx: 1,
                overflow: false
            }
        );
    }

    #[test]
    fn single_tier_family() {
        let one = vec![Tier {
            name: "m".into(),
            ctx: 4096,
        }];
        assert_eq!(
            pick_tier(&one, None, 10, SESSION),
            Pick {
                idx: 0,
                overflow: false
            }
        );
        assert_eq!(
            pick_tier(&one, Some(0), 4000, SESSION),
            Pick {
                idx: 0,
                overflow: true
            }
        );
    }

    #[test]
    fn memory_set_get_current() {
        let t = tiers();
        let now = Instant::now();
        let mut m = TierMemory::new();
        assert_eq!(m.current("k", &t, now, None), None);
        assert_eq!(m.set("k", "s130k", now), None);
        assert_eq!(m.get("k"), Some("s130k"));
        assert_eq!(m.current("k", &t, now, None), Some(1));
        assert_eq!(m.set("k", "s130k", now), None);
        assert_eq!(m.set("k", "s200k", now).as_deref(), Some("s130k"));
        assert_eq!(m.current("k", &t, now, None), Some(2));
        // A tier that disappeared from the list is not current.
        m.set("gone", "s999k", now);
        assert_eq!(m.current("gone", &t, now, None), None);
        assert_eq!(m.get("gone"), Some("s999k"));
    }

    #[test]
    fn memory_idle_expiry() {
        let t = tiers();
        let start = Instant::now();
        let idle = Some(Duration::from_secs(300));
        let mut m = TierMemory::new();
        m.set("k", "s100k", start);
        assert_eq!(
            m.current("k", &t, start + Duration::from_secs(300), idle),
            Some(0)
        );
        assert_eq!(
            m.current("k", &t, start + Duration::from_secs(301), idle),
            None
        );
        assert_eq!(
            m.current("k", &t, start + Duration::from_secs(10_000), None),
            Some(0)
        );
        // `get` ignores age.
        assert_eq!(m.get("k"), Some("s100k"));
        // Using it again refreshes the timer.
        m.set("k", "s100k", start + Duration::from_secs(600));
        assert_eq!(
            m.current("k", &t, start + Duration::from_secs(800), idle),
            Some(0)
        );
    }

    #[test]
    fn memory_evicts_least_recently_used() {
        let start = Instant::now();
        let mut m = TierMemory::new();
        for i in 0..TierMemory::CAPACITY {
            m.set(
                &format!("k{i}"),
                "s100k",
                start + Duration::from_millis(i as u64),
            );
        }
        // Touch k0 so k1 becomes the oldest.
        let later = start + Duration::from_secs(10);
        m.set("k0", "s100k", later);
        m.set("new", "s100k", later + Duration::from_millis(1));
        assert_eq!(m.entries.len(), TierMemory::CAPACITY);
        assert!(m.get("k0").is_some());
        assert!(m.get("k1").is_none());
        assert!(m.get("k2").is_some());
        assert!(m.get("new").is_some());
    }
}
