//! Deterministic hand synergy targets for the 16-DoF simbot hands.

use crate::contracts::{ArmSide, HandSynergy};

/// Target angles for the four three-joint fingers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FingerTarget {
    /// Metacarpophalangeal flexion (rad).
    pub mcp_rad: f64,
    /// Proximal interphalangeal flexion (rad).
    pub pip_rad: f64,
    /// Distal interphalangeal flexion (rad).
    pub dip_rad: f64,
}

/// Target angles for one complete five-finger hand.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HandTargets {
    /// Index finger.
    pub index: FingerTarget,
    /// Middle finger.
    pub middle: FingerTarget,
    /// Ring finger.
    pub ring: FingerTarget,
    /// Little finger.
    pub pinky: FingerTarget,
    /// Thumb opposition (rad).
    pub thumb_opposition_rad: f64,
    /// Thumb base flexion/abduction (rad).
    pub thumb_flexion_rad: f64,
    /// Thumb metacarpophalangeal flexion (rad).
    pub thumb_mcp_rad: f64,
    /// Thumb interphalangeal flexion (rad).
    pub thumb_ip_rad: f64,
}

const OPEN: FingerTarget = FingerTarget {
    mcp_rad: 0.04,
    pip_rad: 0.04,
    dip_rad: 0.03,
};

/// Map a named synergy to a complete deterministic hand joint target.
pub fn synergy_targets(_side: ArmSide, synergy: HandSynergy) -> HandTargets {
    match synergy {
        HandSynergy::Open => HandTargets {
            index: OPEN,
            middle: OPEN,
            ring: OPEN,
            pinky: OPEN,
            thumb_opposition_rad: 0.0,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.0,
            thumb_ip_rad: 0.0,
        },
        HandSynergy::Pinch => HandTargets {
            index: OPEN,
            middle: OPEN,
            ring: OPEN,
            pinky: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            thumb_opposition_rad: -0.10,
            thumb_flexion_rad: 0.25,
            thumb_mcp_rad: 1.20,
            thumb_ip_rad: 1.25,
        },
        HandSynergy::Brace => HandTargets {
            index: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            middle: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            ring: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            pinky: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            thumb_opposition_rad: -0.10,
            thumb_flexion_rad: 0.25,
            thumb_mcp_rad: 1.20,
            thumb_ip_rad: 1.25,
        },
        HandSynergy::PinchOpen => HandTargets {
            index: OPEN,
            middle: OPEN,
            ring: OPEN,
            pinky: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            thumb_opposition_rad: -0.72,
            thumb_flexion_rad: 0.05,
            thumb_mcp_rad: 1.30,
            thumb_ip_rad: 1.05,
        },
        HandSynergy::Power => HandTargets {
            index: FingerTarget {
                mcp_rad: 0.52,
                pip_rad: 0.62,
                dip_rad: 0.38,
            },
            middle: FingerTarget {
                mcp_rad: 0.56,
                pip_rad: 0.66,
                dip_rad: 0.40,
            },
            ring: FingerTarget {
                mcp_rad: 0.54,
                pip_rad: 0.64,
                dip_rad: 0.38,
            },
            pinky: FingerTarget {
                mcp_rad: 0.48,
                pip_rad: 0.58,
                dip_rad: 0.34,
            },
            thumb_opposition_rad: 0.05,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.05,
            thumb_ip_rad: 0.0,
        },
        HandSynergy::Comb => HandTargets {
            index: FingerTarget {
                mcp_rad: 0.10,
                pip_rad: 0.04,
                dip_rad: 0.03,
            },
            middle: FingerTarget {
                mcp_rad: 0.10,
                pip_rad: 0.04,
                dip_rad: 0.03,
            },
            ring: FingerTarget {
                mcp_rad: 0.10,
                pip_rad: 0.04,
                dip_rad: 0.03,
            },
            pinky: FingerTarget {
                mcp_rad: 0.10,
                pip_rad: 0.04,
                dip_rad: 0.03,
            },
            thumb_opposition_rad: 0.0,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.0,
            thumb_ip_rad: 0.0,
        },
        HandSynergy::Hook => HandTargets {
            index: FingerTarget {
                mcp_rad: 0.86,
                pip_rad: 1.18,
                dip_rad: 0.92,
            },
            middle: FingerTarget {
                mcp_rad: 0.90,
                pip_rad: 1.20,
                dip_rad: 0.94,
            },
            ring: OPEN,
            pinky: OPEN,
            thumb_opposition_rad: 0.20,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.20,
            thumb_ip_rad: 0.16,
        },
        HandSynergy::Pad => HandTargets {
            index: FingerTarget {
                mcp_rad: 0.12,
                pip_rad: 0.10,
                dip_rad: 0.06,
            },
            middle: FingerTarget {
                mcp_rad: 0.14,
                pip_rad: 0.10,
                dip_rad: 0.06,
            },
            ring: OPEN,
            pinky: OPEN,
            thumb_opposition_rad: 0.42,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.26,
            thumb_ip_rad: 0.18,
        },
        HandSynergy::Cradle => HandTargets {
            // Palm-up support for the lower two layers. The thumb stays
            // slightly clear of its hard stop while the fingers form a
            // shallow cup around the cube.
            index: FingerTarget {
                mcp_rad: 0.52,
                pip_rad: 0.62,
                dip_rad: 0.38,
            },
            middle: FingerTarget {
                mcp_rad: 0.56,
                pip_rad: 0.66,
                dip_rad: 0.40,
            },
            ring: FingerTarget {
                mcp_rad: 0.54,
                pip_rad: 0.64,
                dip_rad: 0.38,
            },
            pinky: FingerTarget {
                mcp_rad: 0.48,
                pip_rad: 0.58,
                dip_rad: 0.34,
            },
            thumb_opposition_rad: 0.0,
            thumb_flexion_rad: 0.0,
            thumb_mcp_rad: 0.06,
            thumb_ip_rad: 0.06,
        },
        HandSynergy::LayerPinch => HandTargets {
            // The thumb and outer finger grip opposite layer faces while
            // the other three digits curl clear of the cube and table.
            index: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            middle: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            ring: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            pinky: FingerTarget {
                mcp_rad: 1.28,
                pip_rad: 0.50,
                dip_rad: 0.55,
            },
            thumb_opposition_rad: -0.10,
            thumb_flexion_rad: 0.25,
            thumb_mcp_rad: 1.20,
            thumb_ip_rad: 1.25,
        },
        HandSynergy::LayerRelease => HandTargets {
            // Gentle partial release from a layer pinch; the other digits
            // stay extended and clear while the grip loosens.
            index: OPEN,
            middle: OPEN,
            ring: OPEN,
            pinky: FingerTarget {
                mcp_rad: 1.10,
                pip_rad: 0.42,
                dip_rad: 0.45,
            },
            thumb_opposition_rad: -0.18,
            thumb_flexion_rad: 0.20,
            thumb_mcp_rad: 1.10,
            thumb_ip_rad: 1.10,
        },
    }
}

/// Return every `(joint_suffix, target_rad)` pair for a hand synergy.
pub fn synergy_joint_targets(
    side: ArmSide,
    synergy: HandSynergy,
) -> Vec<(String, f64)> {
    let targets = synergy_targets(side, synergy);
    let prefix = side.as_str();
    let fingers = [
        ("index", targets.index),
        ("middle", targets.middle),
        ("ring", targets.ring),
        ("pinky", targets.pinky),
    ];
    let mut result = Vec::with_capacity(16);
    for (finger, target) in fingers {
        result.push((format!("{prefix}_{finger}_mcp"), target.mcp_rad));
        result.push((format!("{prefix}_{finger}_pip"), target.pip_rad));
        result.push((format!("{prefix}_{finger}_dip"), target.dip_rad));
    }
    result.push((
        format!("{prefix}_thumb_opposition"),
        targets.thumb_opposition_rad,
    ));
    result.push((format!("{prefix}_thumb_flexion"), targets.thumb_flexion_rad));
    result.push((format!("{prefix}_thumb_mcp"), targets.thumb_mcp_rad));
    result.push((format!("{prefix}_thumb_ip"), targets.thumb_ip_rad));
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_synergy_produces_all_sixteen_named_hand_joints() {
        for side in ArmSide::ALL {
            for synergy in [
                HandSynergy::Open,
                HandSynergy::Pinch,
                HandSynergy::Brace,
                HandSynergy::PinchOpen,
                HandSynergy::Power,
                HandSynergy::Comb,
                HandSynergy::Hook,
                HandSynergy::Pad,
                HandSynergy::LayerPinch,
                HandSynergy::LayerRelease,
                HandSynergy::Cradle,
            ] {
                let targets = synergy_joint_targets(side, synergy);
                assert_eq!(targets.len(), 16);
                assert!(targets.iter().all(|(_, value)| value.is_finite()));
                assert!(
                    targets
                        .iter()
                        .all(|(name, _)| name.starts_with(side.as_str()))
                );
            }
        }
    }
}
