use safetensors::SafeTensors;

pub mod quantize;

/// The embedding table extracted from a HuggingFace model.
///
/// Rows are token embeddings, columns are embedding dimensions.
/// Values are quantized to int16 for storage in F_q field elements.
#[derive(Debug, Clone)]
pub struct EmbeddingTable {
    /// Shape: [vocab_size, d_model]
    pub vocab_size: usize,
    pub d_model: usize,
    /// Row-major: table[token_id][dim] = data[token_id * d_model + dim]
    pub data: Vec<i16>,
    /// Scale factor for dequantization: original_f32 = data * scale
    pub scale: f32,
    /// The name of the tensor found in the safetensors file.
    pub tensor_name: String,
}

/// Errors that can occur during model loading.
#[derive(Debug)]
pub enum LoadError {
    Io(std::io::Error),
    Safetensors(String),
    MissingTensor(String),
    EmptyTable,
    UnsupportedDtype(String),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "I/O error: {}", e),
            LoadError::Safetensors(msg) => write!(f, "Safetensors error: {}", msg),
            LoadError::MissingTensor(name) => write!(f, "Tensor '{}' not found in model", name),
            LoadError::EmptyTable => write!(f, "Embedding table is empty"),
            LoadError::UnsupportedDtype(dt) => write!(f, "Unsupported dtype: {}", dt),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}

/// Candidate tensor names for the embedding table, in order of preference.
const EMBED_TENSOR_NAMES: &[&str] = &[
    "model.embed_tokens.weight",
    "transformer.wte.weight",
    "transformer.word_embeddings.weight",
    "gpt_neox.embed_in.weight",
    "model.decoder.embed_tokens.weight",
    "lm_head.weight", // often tied with embed_tokens
];

/// Convert raw tensor bytes to f32 based on dtype.
fn convert_to_f32(data: &[u8], dtype: safetensors::Dtype) -> Result<Vec<f32>, String> {
    match dtype {
        safetensors::Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        safetensors::Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|b| {
                let bits = u16::from_le_bytes([b[0], b[1]]) as u32;
                f32::from_bits(bits << 16)
            })
            .collect()),
        safetensors::Dtype::F16 => Ok(data
            .chunks_exact(2)
            .map(|b| {
                let bits = u16::from_le_bytes([b[0], b[1]]);
                half_to_f32(bits)
            })
            .collect()),
        other => Err(format!("{:?}", other)),
    }
}

/// Convert a half-precision (IEEE 754-2008) float to f32.
fn half_to_f32(h: u16) -> f32 {
    let h = h as u32;
    let sign = (h >> 15) & 1;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x3FF;

    if exp == 0 {
        // Zero or subnormal
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: convert to normalized f32
            let e = mant.leading_zeros() - 21; // 32-11 = 21
            let m = (mant << (14 + e)) & 0x7F_FFFF;
            let exp_f32 = 127 - 14 - e;
            f32::from_bits((sign << 31) | ((exp_f32 as u32) << 23) | (m & 0x7F_FFFF))
        }
    } else if exp == 0x1F {
        // Infinity or NaN
        if mant == 0 {
            f32::from_bits((sign << 31) | 0x7F80_0000) // infinity
        } else {
            f32::from_bits((sign << 31) | 0x7FC0_0000) // NaN (quiet)
        }
    } else {
        // Normalized
        let exp_f32 = (exp as u32) + 127 - 15;
        f32::from_bits((sign << 31) | (exp_f32 << 23) | (mant << 13))
    }
}

/// Load the embedding table from a safetensors file.
///
/// The file can be a single safetensors file or a shard (e.g., model-00001-of-00002.safetensors).
/// For sharded models, pass any shard — the function looks for the embedding tensor.
/// For multi-shard models where embed_tokens is not in the first shard, use `load_from_bytes`.
pub fn load_embedding_table(path: &std::path::Path) -> Result<EmbeddingTable, LoadError> {
    let data = std::fs::read(path)?;
    load_embedding_table_from_bytes(&data)
}

/// Load the embedding table from safetensors bytes (useful when you already have the data in memory).
pub fn load_embedding_table_from_bytes(data: &[u8]) -> Result<EmbeddingTable, LoadError> {
    let tensors = SafeTensors::deserialize(data)
        .map_err(|e| LoadError::Safetensors(e.to_string()))?;

    let tensor_list = tensors.tensors();

    // Try each candidate tensor name
    for &name in EMBED_TENSOR_NAMES {
        if let Some((_tensor_name, tensor_info)) = tensor_list.iter().find(|(n, _)| n == name) {
            let tensor = tensors
                .tensor(name)
                .map_err(|e| LoadError::Safetensors(e.to_string()))?;
            let shape = tensor_info.shape();

            // Expect shape [vocab_size, d_model]
            if shape.len() != 2 {
                continue; // wrong shape, try next candidate
            }

            let vocab_size = shape[0];
            let d_model = shape[1];

            if vocab_size == 0 || d_model == 0 {
                return Err(LoadError::EmptyTable);
            }

            // Convert raw bytes to f32 based on dtype
            let f32_data = convert_to_f32(tensor.data(), tensor.dtype())
                .map_err(|e| LoadError::UnsupportedDtype(e))?;

            // Quantize to int16
            let (quantized, scale) = quantize::symmetric_quantize_f32_to_i16(&f32_data);

            return Ok(EmbeddingTable {
                vocab_size,
                d_model,
                data: quantized,
                scale,
                tensor_name: name.to_string(),
            });
        }
    }

    // List available tensors for a helpful error message
    let available: Vec<&str> = tensor_list.iter().map(|(n, _)| n.as_str()).collect();
    Err(LoadError::MissingTensor(format!(
        "none of {:?} found. Available tensors: {:?}",
        EMBED_TENSOR_NAMES, available
    )))
}

/// Access a single embedding row by token_id.
impl EmbeddingTable {
    pub fn get_embedding(&self, token_id: usize) -> &[i16] {
        let start = token_id * self.d_model;
        &self.data[start..start + self.d_model]
    }

    /// Dequantize the retrieved embedding back to f32.
    pub fn dequantize(&self, values: &[i16]) -> Vec<f32> {
        values.iter().map(|&v| v as f32 * self.scale).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_candidate_names_are_sorted() {
        // model.embed_tokens.weight must be tried first (most common)
        assert_eq!(EMBED_TENSOR_NAMES[0], "model.embed_tokens.weight");
    }

    #[test]
    fn test_empty_data_error() {
        let result = load_embedding_table_from_bytes(&[]);
        assert!(result.is_err());
    }

    #[test]
    fn test_dequantize_roundtrip() {
        let table = EmbeddingTable {
            vocab_size: 1,
            d_model: 3,
            data: vec![1000, 0, -500],
            scale: 0.001,
            tensor_name: "test".into(),
        };
        let deq = table.dequantize(&[32767, 0, -32768]);
        assert!((deq[0] - 32.767).abs() < 0.001);
        assert_eq!(deq[1], 0.0);
        assert!((deq[2] - (-32.768)).abs() < 0.001);
    }
}
