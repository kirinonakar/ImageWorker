use super::*;
use media::animation::Animation;

pub(super) fn stream(animation: Animation, start: f32, tx: &Sender<PlaybackFrame>) -> Result<()> {
    let mut end = 0.;
    let mut start = start;
    for (i, frame) in (animation.frames)().enumerate() {
        let restart = i != 0 && i % animation.count == 0;
        if restart {
            end = 0.;
            start = 0.;
        }
        if tx.is_closed() {
            break;
        }
        let (mut pixels, delay) = frame?;
        end += delay;
        if end <= start {
            continue;
        }
        for p in pixels.pixels_mut() {
            p.0.swap(0, 2);
        }
        if tx
            .send_blocking(PlaybackFrame {
                pixels,
                restart,
                delay: delay.min(end - start),
                end,
            })
            .is_err()
        {
            break;
        }
    }
    Ok(())
}
