//! Touch-screen gesture tracking for the viewer.
//!
//! Winit delivers raw touch points on Wayland. We turn them into camera
//! deltas here so the rendering and widget code stays independent of the
//! platform event representation.

use std::collections::HashMap;

use winit::event::{DeviceId, Touch, TouchPhase};

/// Camera movement accumulated from touch input.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TouchDelta {
    /// Logarithm of the two-finger distance ratio. Positive means spreading.
    pub zoom_log: f64,
    /// One-finger drag delta in physical screen pixels.
    pub orbit: (f64, f64),
}

#[derive(Default)]
pub struct TouchTracker {
    active: HashMap<(DeviceId, u64), (f64, f64)>,
    last_distance: Option<f64>,
    single_last: Option<(f64, f64)>,
}

impl TouchTracker {
    /// Feed one touch event. Returns camera movement caused by a one-finger
    /// drag or a two-finger pinch. A second finger starting or ending does not
    /// itself create a jump.
    pub fn handle(&mut self, touch: &Touch) -> TouchDelta {
        let key = (touch.device_id, touch.id);
        let position = (touch.location.x, touch.location.y);

        match touch.phase {
            TouchPhase::Started | TouchPhase::Moved => {
                self.active.insert(key, position);
            }
            TouchPhase::Ended | TouchPhase::Cancelled => {
                self.active.remove(&key);
            }
        }

        let mut points: Vec<(f64, f64)> =
            self.active.values().copied().collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));

        if points.len() >= 2 {
            let (ax, ay) = points[0];
            let (bx, by) = points[1];
            let distance = ((ax - bx).powi(2) + (ay - by).powi(2)).sqrt();

            let zoom_log = match self.last_distance {
                Some(previous) if previous > f64::EPSILON => {
                    (distance / previous).ln()
                }
                _ => 0.0,
            };

            self.last_distance = Some(distance);
            self.single_last = None;

            return TouchDelta {
                zoom_log,
                orbit: (0.0, 0.0),
            };
        }

        if points.len() == 1 {
            let (x, y) = points[0];
            let orbit = if let Some((last_x, last_y)) = self.single_last {
                (x - last_x, y - last_y)
            } else {
                (0.0, 0.0)
            };
            self.single_last = Some((x, y));
            self.last_distance = None;
            return TouchDelta {
                zoom_log: 0.0,
                orbit,
            };
        }

        self.clear();
        TouchDelta::default()
    }

    /// Whether this finger is currently tracked.
    pub fn is_active(&self, device_id: DeviceId, id: u64) -> bool {
        self.active.contains_key(&(device_id, id))
    }

    /// Forget every active touch. Used when the window loses focus or the
    /// pointer leaves the scene.
    pub fn clear(&mut self) {
        self.active.clear();
        self.last_distance = None;
        self.single_last = None;
    }

    #[cfg(test)]
    pub(crate) fn active_count(&self) -> usize {
        self.active.len()
    }
}

#[cfg(test)]
mod tests {
    use winit::{dpi::PhysicalPosition, event::Force};

    use super::*;

    fn touch(id: u64, phase: TouchPhase, x: f64, y: f64) -> Touch {
        Touch {
            device_id: DeviceId::dummy(),
            phase,
            location: PhysicalPosition::new(x, y),
            force: None::<Force>,
            id,
        }
    }

    #[test]
    fn spreading_two_fingers_zooms_in() {
        let mut tracker = TouchTracker::default();
        assert_eq!(
            tracker.handle(&touch(1, TouchPhase::Started, 0.0, 0.0)),
            TouchDelta::default()
        );
        assert_eq!(
            tracker.handle(&touch(2, TouchPhase::Started, 10.0, 0.0)),
            TouchDelta::default()
        );

        let delta = tracker.handle(&touch(2, TouchPhase::Moved, 20.0, 0.0));

        assert!((delta.zoom_log - 2.0_f64.ln()).abs() < 1e-12);
        assert_eq!(delta.orbit, (0.0, 0.0));
    }

    #[test]
    fn one_finger_drag_reports_screen_delta() {
        let mut tracker = TouchTracker::default();
        assert_eq!(
            tracker.handle(&touch(1, TouchPhase::Started, 10.0, 10.0)),
            TouchDelta::default()
        );

        let delta = tracker.handle(&touch(1, TouchPhase::Moved, 25.0, 18.0));

        assert_eq!(delta.zoom_log, 0.0);
        assert_eq!(delta.orbit, (15.0, 8.0));
    }

    #[test]
    fn adding_second_finger_does_not_jump() {
        let mut tracker = TouchTracker::default();
        tracker.handle(&touch(1, TouchPhase::Started, 10.0, 10.0));
        tracker.handle(&touch(1, TouchPhase::Moved, 20.0, 10.0));
        let delta = tracker.handle(&touch(2, TouchPhase::Started, 40.0, 10.0));

        assert_eq!(delta, TouchDelta::default());
        assert_eq!(tracker.active_count(), 2);
    }

    #[test]
    fn cancel_clears_active_touches() {
        let mut tracker = TouchTracker::default();
        tracker.handle(&touch(1, TouchPhase::Started, 10.0, 10.0));
        tracker.handle(&touch(1, TouchPhase::Cancelled, 10.0, 10.0));

        assert_eq!(tracker.active_count(), 0);
    }
}
