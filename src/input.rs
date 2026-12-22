use crate::gesture::InputAction;
use anyhow::{Context, Result};
use evdev::uinput::{VirtualDevice, VirtualDeviceBuilder};
use evdev::{
    AbsInfo, AbsoluteAxisType, AttributeSet, EventType, InputEvent, Key, RelativeAxisType,
    UinputAbsSetup,
};
use tracing::{debug, info};

const ABS_MAX: i32 = 65535;
const HI_RES_PER_NOTCH: i32 = 120;

/// Kernel-level virtual pointer device backed by `/dev/uinput` for Wayland compatibility.
pub struct VirtualPointer {
    device: Option<VirtualDevice>,
    left_pressed: bool,
    wheel_remainder: i32,
}

impl VirtualPointer {
    pub fn create(dry_run: bool) -> Result<Self> {
        if dry_run {
            info!("Input backend running in --dry-run mode (no /dev/uinput events emitted)");
            return Ok(Self {
                device: None,
                left_pressed: false,
                wheel_remainder: 0,
            });
        }

        let mut keys = AttributeSet::<Key>::new();
        keys.insert(Key::BTN_LEFT);
        keys.insert(Key::BTN_RIGHT);
        keys.insert(Key::BTN_MIDDLE);

        let mut rel_axes = AttributeSet::<RelativeAxisType>::new();
        rel_axes.insert(RelativeAxisType::REL_WHEEL);
        rel_axes.insert(RelativeAxisType::REL_WHEEL_HI_RES);

        let abs_x = UinputAbsSetup::new(
            AbsoluteAxisType::ABS_X,
            AbsInfo::new(ABS_MAX / 2, 0, ABS_MAX, 0, 0, 0),
        );
        let abs_y = UinputAbsSetup::new(
            AbsoluteAxisType::ABS_Y,
            AbsInfo::new(ABS_MAX / 2, 0, ABS_MAX, 0, 0, 0),
        );

        let device = VirtualDeviceBuilder::new()
            .context(
                "Failed to open /dev/uinput. Ensure your user is in the 'input' group and has a udev rule granting rw access to /dev/uinput.",
            )?
            .name("Jarvis Hand Gestures Virtual Pointer")
            .with_keys(&keys)?
            .with_relative_axes(&rel_axes)?
            .with_absolute_axis(&abs_x)?
            .with_absolute_axis(&abs_y)?
            .build()
            .context("Failed to build /dev/uinput virtual pointer device")?;

        info!("Created /dev/uinput virtual pointer device");

        Ok(Self {
            device: Some(device),
            left_pressed: false,
            wheel_remainder: 0,
        })
    }

    pub fn emit(&mut self, action: InputAction) -> Result<()> {
        let Some(dev) = self.device.as_mut() else {
            debug!(?action, "[dry-run] action");
            return Ok(());
        };

        match action {
            InputAction::MoveAbsolute { x, y } => {
                let ix = (x.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
                let iy = (y.clamp(0.0, 1.0) * ABS_MAX as f32).round() as i32;
                dev.emit(&[
                    InputEvent::new(EventType::ABSOLUTE, AbsoluteAxisType::ABS_X.0, ix),
                    InputEvent::new(EventType::ABSOLUTE, AbsoluteAxisType::ABS_Y.0, iy),
                ])?;
            }
            InputAction::LeftDown => {
                if !self.left_pressed {
                    self.left_pressed = true;
                    dev.emit(&[InputEvent::new(EventType::KEY, Key::BTN_LEFT.code(), 1)])?;
                }
            }
            InputAction::LeftUp => {
                if self.left_pressed {
                    self.left_pressed = false;
                    dev.emit(&[InputEvent::new(EventType::KEY, Key::BTN_LEFT.code(), 0)])?;
                }
            }
            InputAction::RightClick => {
                dev.emit(&[InputEvent::new(EventType::KEY, Key::BTN_RIGHT.code(), 1)])?;
                dev.emit(&[InputEvent::new(EventType::KEY, Key::BTN_RIGHT.code(), 0)])?;
            }
            InputAction::ScrollHiRes(delta) => {
                if delta == 0 {
                    return Ok(());
                }
                self.wheel_remainder += delta;
                let notches = self.wheel_remainder / HI_RES_PER_NOTCH;
                self.wheel_remainder -= notches * HI_RES_PER_NOTCH;

                if notches != 0 {
                    dev.emit(&[
                        InputEvent::new(
                            EventType::RELATIVE,
                            RelativeAxisType::REL_WHEEL_HI_RES.0,
                            delta,
                        ),
                        InputEvent::new(
                            EventType::RELATIVE,
                            RelativeAxisType::REL_WHEEL.0,
                            notches,
                        ),
                    ])?;
                } else {
                    dev.emit(&[InputEvent::new(
                        EventType::RELATIVE,
                        RelativeAxisType::REL_WHEEL_HI_RES.0,
                        delta,
                    )])?;
                }
            }
        }

        Ok(())
    }
}

impl Drop for VirtualPointer {
    fn drop(&mut self) {
        if self.left_pressed
            && let Some(dev) = self.device.as_mut()
        {
            let _ = dev.emit(&[InputEvent::new(EventType::KEY, Key::BTN_LEFT.code(), 0)]);
        }
    }
}
