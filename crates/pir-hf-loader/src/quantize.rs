/// Symmetric int16 quantization: maps float32 values to the range [-32768, 32767].
///
/// Scale factor: s = max(|x|) / 32767
/// Quantize: q(x) = round(x / s), clamped to [-32768, 32767]
/// Dequantize: x̂ = q * s
///
/// This is the standard approach used in quantized LLM inference (GGUF, GPTQ).
/// SNR for typical embedding distributions (σ ≈ 0.02-0.05 for Qwen) is > 80dB.

/// Quantize a slice of f32 values to i16 using symmetric quantization.
///
/// Returns (quantized_values, scale_factor).
/// Each quantized value = round(x / scale), clamped to [-32768, 32767].
pub fn symmetric_quantize_f32_to_i16(values: &[f32]) -> (Vec<i16>, f32) {
    if values.is_empty() {
        return (vec![], 1.0);
    }

    let max_abs = values
        .iter()
        .map(|&x| x.abs())
        .fold(0.0f32, f32::max);

    if max_abs == 0.0 {
        return (vec![0i16; values.len()], 1.0);
    }

    let scale = max_abs / 32767.0;
    let inv_scale = 1.0 / scale;

    let quantized: Vec<i16> = values
        .iter()
        .map(|&x| {
            let q = (x * inv_scale).round() as i32;
            q.clamp(-32768, 32767) as i16
        })
        .collect();

    (quantized, scale)
}

/// Dequantize a single i16 value back to f32.
pub fn dequantize_i16_to_f32(value: i16, scale: f32) -> f32 {
    value as f32 * scale
}

/// Dequantize a slice of i16 values back to f32.
pub fn dequantize_i16_to_f32_batch(values: &[i16], scale: f32) -> Vec<f32> {
    values.iter().map(|&v| dequantize_i16_to_f32(v, scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_empty() {
        let (q, s) = symmetric_quantize_f32_to_i16(&[]);
        assert!(q.is_empty());
        assert_eq!(s, 1.0);
    }

    #[test]
    fn test_all_zeros() {
        let vals = vec![0.0f32; 100];
        let (q, s) = symmetric_quantize_f32_to_i16(&vals);
        assert_eq!(q, vec![0i16; 100]);
        assert_eq!(s, 1.0);
    }

    #[test]
    fn test_symmetric_range() {
        let vals = vec![-1.0, 0.0, 1.0];
        let (q, s) = symmetric_quantize_f32_to_i16(&vals);
        // max_abs = 1.0, scale = 1.0 / 32767
        assert!((s - 1.0 / 32767.0).abs() < 1e-10);
        assert_eq!(q[0], -32767);
        assert_eq!(q[1], 0);
        assert_eq!(q[2], 32767);
    }

    #[test]
    fn test_roundtrip_typical_embedding() {
        // Typical embedding values for Qwen-like models
        let vals: Vec<f32> = (0..1000)
            .map(|i| 0.02 * ((i as f32 * 0.1).sin()))
            .collect();
        let (quantized, scale) = symmetric_quantize_f32_to_i16(&vals);
        let recovered = dequantize_i16_to_f32_batch(&quantized, scale);

        let mse: f32 = vals
            .iter()
            .zip(&recovered)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            / vals.len() as f32;

        let signal: f32 = vals.iter().map(|x| x.powi(2)).sum::<f32>() / vals.len() as f32;
        let snr_db = 10.0 * (signal / mse).log10();

        // SNR should be well above 60dB for typical embeddings with int16
        assert!(snr_db > 60.0, "SNR too low: {} dB", snr_db);
    }

    #[test]
    fn test_clamp_to_i16_range() {
        let vals = vec![-100.0f32, 0.0, 100.0];
        let (q, _s) = symmetric_quantize_f32_to_i16(&vals);
        // max_abs = 100, scale = 100/32767
        assert_eq!(q[0], -32767);
        assert_eq!(q[1], 0);
        assert_eq!(q[2], 32767);
    }

    #[test]
    fn test_scale_recovery() {
        let vals = vec![0.5, -0.3, 0.1, -0.9, 0.0];
        let (q, s) = symmetric_quantize_f32_to_i16(&vals);
        let recovered = dequantize_i16_to_f32_batch(&q, s);

        for (orig, rec) in vals.iter().zip(&recovered) {
            let error = (orig - rec).abs();
            assert!(error < s * 1.5, "error {} exceeds scale {} for value {}", error, s, orig);
        }
    }
}
