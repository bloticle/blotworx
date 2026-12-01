//! Nintendo 3DS (`target_os = "horizon"`) hardware NDSP PCM16 audio endpoint.
use super::*;

extern "C" {
    fn bw3ds_audio_init(sample_rate: u32) -> i32;
    fn bw3ds_audio_submit(stereo_pcm: *const i16, frames: u32) -> i32;
    fn bw3ds_audio_slot_done(slot: i32) -> i32;
}

pub struct Endpoint;

pub struct Buffer {
    slot: i32,
}

impl Endpoint {
    pub fn open() -> Result<Self> {
        let ok = unsafe { bw3ds_audio_init(RATE) };
        ensure!(ok != 0, "3DS NDSP audio init failed (missing dspfirm.cdc?)");
        Ok(Self)
    }

    pub fn submit(&self, samples: Vec<i16>) -> Result<Buffer> {
        let frames = (samples.len() / 2) as u32;
        if frames == 0 {
            return Ok(Buffer { slot: -1 });
        }
        // Non-blocking submit onto 16-slot hardware NDSP ring buffer (never stalls main thread!)
        let slot = unsafe { bw3ds_audio_submit(samples.as_ptr(), frames) };
        Ok(Buffer { slot })
    }
}

impl Buffer {
    pub fn done(&self) -> bool {
        if self.slot < 0 {
            return true;
        }
        unsafe { bw3ds_audio_slot_done(self.slot) != 0 }
    }
}
