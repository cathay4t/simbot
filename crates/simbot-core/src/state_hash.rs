//! Canonical state hashing for deterministic replay verification.

use sha2::{Digest, Sha256};

use crate::state::{
    ContactSummary, EndEffectorState, JointTorqueState, StateSnapshot,
};

/// Compute a stable SHA-256 digest over physical state values.
///
/// Wall-clock time, skill status, and allocator layout are intentionally not
/// represented. Contacts are sorted into a canonical order so solver contact
/// ordering cannot create a false replay mismatch.
pub fn deterministic_state_hash(snapshot: &StateSnapshot) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hash_u64(&mut hasher, snapshot.sequence);
    hash_f64(&mut hasher, snapshot.sim_time);
    hash_array(&mut hasher, &snapshot.cube.position_m);
    hash_array(&mut hasher, &snapshot.cube.orientation_quat);
    hash_array(&mut hasher, &snapshot.cube.linear_velocity_m_s);
    hash_array(&mut hasher, &snapshot.cube.angular_velocity_rad_s);
    hash_len(&mut hasher, snapshot.cube.hinge_angles.len());
    for hinge in &snapshot.cube.hinge_angles {
        hash_str(&mut hasher, &hinge.name);
        hash_f64(&mut hasher, hinge.angle_rad);
    }
    match &snapshot.robot {
        Some(robot) => {
            hasher.update([1]);
            hash_len(&mut hasher, robot.joints.len());
            for joint in &robot.joints {
                hash_str(&mut hasher, &joint.name);
                hash_f64(&mut hasher, joint.position_rad);
                hash_f64(&mut hasher, joint.velocity_rad_s);
            }
            hash_torques(&mut hasher, &robot.gravity_bias_torques_nm);
        }
        None => hasher.update([0]),
    }
    for end_effector in &snapshot.end_effectors {
        hash_end_effector(&mut hasher, end_effector.as_ref());
    }
    hash_len(&mut hasher, snapshot.actuator_forces.len());
    for actuator in &snapshot.actuator_forces {
        hash_str(&mut hasher, &actuator.name);
        hash_f64(&mut hasher, actuator.force_nm);
    }
    hash_u64(&mut hasher, snapshot.total_contacts as u64);
    hash_u64(&mut hasher, snapshot.active_contacts as u64);
    hash_f64(&mut hasher, snapshot.max_penetration_m);
    hash_f64(&mut hasher, snapshot.max_contact_force_n);
    hasher.update([u8::from(snapshot.finite)]);
    let mut contacts: Vec<&ContactSummary> = snapshot.contacts.iter().collect();
    contacts.sort_by(contact_order);
    hash_len(&mut hasher, contacts.len());
    for contact in contacts {
        hash_contact(&mut hasher, contact);
    }
    hasher.finalize().into()
}

/// Lowercase hexadecimal rendering of a state digest.
pub fn state_hash_hex(snapshot: &StateSnapshot) -> String {
    deterministic_state_hash(snapshot)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn contact_order(
    left: &&ContactSummary,
    right: &&ContactSummary,
) -> std::cmp::Ordering {
    left.body1
        .cmp(&right.body1)
        .then_with(|| left.body2.cmp(&right.body2))
        .then_with(|| left.geom1.cmp(&right.geom1))
        .then_with(|| left.geom2.cmp(&right.geom2))
        .then_with(|| left.dist_m.total_cmp(&right.dist_m))
        .then_with(|| {
            left.pos_m[0]
                .total_cmp(&right.pos_m[0])
                .then_with(|| left.pos_m[1].total_cmp(&right.pos_m[1]))
                .then_with(|| left.pos_m[2].total_cmp(&right.pos_m[2]))
        })
        .then_with(|| left.total_force_n.total_cmp(&right.total_force_n))
}

fn hash_contact(hasher: &mut Sha256, contact: &ContactSummary) {
    hash_option_str(hasher, contact.body1.as_deref());
    hash_option_str(hasher, contact.body2.as_deref());
    hash_option_str(hasher, contact.geom1.as_deref());
    hash_option_str(hasher, contact.geom2.as_deref());
    hash_f64(hasher, contact.dist_m);
    hash_array(hasher, &contact.pos_m);
    hash_array(hasher, &contact.normal);
    hash_f64(hasher, contact.normal_force_n);
    hash_f64(hasher, contact.total_force_n);
}

fn hash_end_effector(
    hasher: &mut Sha256,
    end_effector: Option<&EndEffectorState>,
) {
    let Some(end_effector) = end_effector else {
        hasher.update([0]);
        return;
    };
    hasher.update([1]);
    hash_array(hasher, &end_effector.position_m);
    hash_array(hasher, &end_effector.palm_normal);
    hash_array(hasher, &end_effector.finger_direction);
    for row in end_effector.palm_rotation {
        hash_array(hasher, &row);
    }
}

fn hash_torques(hasher: &mut Sha256, torques: &[JointTorqueState]) {
    hash_len(hasher, torques.len());
    for torque in torques {
        hash_str(hasher, &torque.name);
        hash_f64(hasher, torque.torque_nm);
    }
}

fn hash_array<const N: usize>(hasher: &mut Sha256, values: &[f64; N]) {
    for &value in values {
        hash_f64(hasher, value);
    }
}

fn hash_option_str(hasher: &mut Sha256, value: Option<&str>) {
    match value {
        Some(value) => {
            hasher.update([1]);
            hash_str(hasher, value);
        }
        None => hasher.update([0]),
    }
}

fn hash_str(hasher: &mut Sha256, value: &str) {
    hash_len(hasher, value.len());
    hasher.update(value.as_bytes());
}

fn hash_f64(hasher: &mut Sha256, value: f64) {
    hasher.update(value.to_bits().to_le_bytes());
}

fn hash_u64(hasher: &mut Sha256, value: u64) {
    hasher.update(value.to_le_bytes());
}

fn hash_len(hasher: &mut Sha256, value: usize) {
    hash_u64(hasher, value as u64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::{CubeState, StateSnapshot};

    fn snapshot() -> StateSnapshot {
        StateSnapshot {
            sequence: 1,
            sim_time: 0.02,
            cube: CubeState {
                body_id: 1,
                position_m: [0.0, -0.12, 0.0285],
                orientation_quat: [1.0, 0.0, 0.0, 0.0],
                linear_velocity_m_s: [0.0; 3],
                angular_velocity_rad_s: [0.0; 3],
                hinge_angles: Vec::new(),
            },
            robot: None,
            end_effectors: [None, None],
            actuator_forces: Vec::new(),
            contacts: Vec::new(),
            total_contacts: 0,
            active_contacts: 0,
            max_penetration_m: 0.0,
            max_contact_force_n: 0.0,
            finite: true,
        }
    }

    #[test]
    fn identical_state_hashes_identically_and_change_is_detected() {
        let first = snapshot();
        let same = snapshot();
        let mut changed = snapshot();
        changed.cube.position_m[0] = 1.0e-6;

        assert_eq!(
            deterministic_state_hash(&first),
            deterministic_state_hash(&same)
        );
        assert_ne!(
            deterministic_state_hash(&first),
            deterministic_state_hash(&changed)
        );
        assert_eq!(state_hash_hex(&first).len(), 64);
    }
}
