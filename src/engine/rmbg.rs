use super::*;

impl Engine {
    pub fn load_rmbg(&mut self, model: &Path, encoder: &Path, vae: &Path) -> Result<()> {
        self.release();
        let a = &self.api;
        let opts = a.options(unsafe { (a.sd_ctx_opt_create)() })?;
        for (key, path) in [
            ("diffusion_model_path", model),
            ("llm_path", encoder),
            ("vae_path", vae),
        ] {
            opts.set(key, path.to_string_lossy().as_ref())?;
        }
        opts.set("backend", "cuda0")?;
        opts.set("auto_fit", true)?;
        opts.set("flash_attn", true)?;
        opts.set("enable_mmap", true)?;
        opts.set("n_threads", 8)?;
        let mut ctx = null_mut();
        a.check(unsafe { (a.sd_ctx_create)(opts.1.0, &mut ctx) })?;
        self.ctx = Some((Owned(ctx, a.sd_ctx_free), 0.));
        Ok(())
    }

    pub fn rmbg_mask(&self, rgb: &image::RgbImage) -> Result<image::GrayImage> {
        let a = &self.api;
        let ctx = self.ctx.as_ref().context("Missing RMBG context")?.0.0;
        let opts = a.options(unsafe { (a.sd_img_gen_opt_create)() })?;
        opts.set("prompt", "Generate a detailed grayscale alpha matte. Map the opaque foreground to white and the background to black. Produce soft, anti-aliased grayscale gradients at the edges of the subject to represent fine details and transparency.")?;
        opts.set("width", rgb.width())?;
        opts.set("height", rgb.height())?;
        opts.set("seed", 0)?;
        opts.set("sample.steps", 4)?;
        opts.set("sample.guidance.txt_cfg", 1.)?;
        opts.set("sample.method", "euler")?;
        // FLUX time shift 1.15 at four equally spaced steps.
        let sigmas = [1., 0.75, 0.5, 0.25, 0.].map(|t: f32| t / (t + (1. - t) * (-1.15f32).exp()));
        a.check(unsafe {
            (a.sd_opt_set_floats)(
                opts.1.0,
                c"sample.sigmas".as_ptr(),
                sigmas.as_ptr(),
                sigmas.len(),
            )
        })?;
        opts.tensors("ref_images", 3, &[rgb])?;
        let mut result = null_mut();
        unsafe {
            a.check((a.sd_generate_image)(ctx, opts.1.0, &mut result))?;
            ensure!(!result.is_null(), "No RMBG result");
            let owned = Owned(result, a.sd_result_free);
            let t = (a.sd_result_get_image)(result, 0);
            let bytes = a.bytes(t, &owned)?;
            let mask = media::decode_image(
                (a.sd_tensor_dim)(t, 1) as u32,
                (a.sd_tensor_dim)(t, 2) as u32,
                (a.sd_tensor_dim)(t, 0),
                bytes,
            )?;
            Ok(mask.into_luma8())
        }
    }
}
