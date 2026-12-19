use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};
use tokenizers::Tokenizer;

pub const HIDDEN: usize = 1280;
pub const HEAD_DIM: usize = 128;
pub const PREFIX: usize = 1060;
pub const CONTEXT: usize = 32768;
pub const VOCAB: usize = 129280;
pub const LAYERS: usize = 12;

fn npy(path: &Path, dtype: &str, shape: &[usize], width: usize) -> Result<(Vec<u8>, usize)> {
    let file = fs::read(path).with_context(|| format!("Reading {}", path.display()))?;
    ensure!(
        file.starts_with(b"\x93NUMPY\x01\x00") && file.len() >= 10,
        "Expected NPY 1.0 at {}",
        path.display()
    );
    let offset = 10 + usize::from(u16::from_le_bytes([file[8], file[9]]));
    let header = std::str::from_utf8(file.get(10..offset).context("Truncated NPY header")?)?;
    let dimensions = shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    let expected_shape = if shape.len() == 1 {
        format!("({dimensions},)")
    } else {
        format!("({dimensions})")
    };
    let expected = shape
        .iter()
        .try_fold(width, |n, d| n.checked_mul(*d))
        .context("NPY size overflow")?;
    ensure!(
        header.contains(&format!("'descr': '{dtype}'"))
            && header.contains("'fortran_order': False")
            && header.contains(&format!("'shape': {expected_shape}"))
            && file.len() - offset == expected,
        "Unexpected NPY layout at {}",
        path.display()
    );
    Ok((file, offset))
}

fn fp16(x: &[u8; 2]) -> f32 {
    let h = u32::from(u16::from_le_bytes(*x));
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 31;
    let mantissa = h & 1023;
    match exp {
        0 => (mantissa as f32 * (1.0 / 16_777_216.0)).copysign(f32::from_bits(sign)),
        31 => f32::from_bits(sign | 0x7f80_0000 | mantissa << 13),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mantissa << 13)),
    }
}

fn row(path: &Path) -> Result<Vec<f32>> {
    let (bytes, offset) = npy(path, "<f2", &[HIDDEN], 2)?;
    Ok(bytes[offset..]
        .as_chunks::<2>()
        .0
        .iter()
        .map(fp16)
        .collect())
}

fn rope(path: &Path) -> Result<Vec<f32>> {
    let (bytes, offset) = npy(path, "<f4", &[CONTEXT, HEAD_DIM], 4)?;
    Ok(bytes[offset..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|p| f32::from_le_bytes(*p))
        .collect())
}

pub struct Assets {
    embeddings: Vec<u8>,
    offset: usize,
    newline: Vec<f32>,
    end: Vec<f32>,
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
    pub tokenizer: Tokenizer,
    pub prefix: Vec<u32>,
}

impl Assets {
    pub fn load(full: &Path, decoder: &Path) -> Result<Self> {
        let tokenizer = Tokenizer::from_file(full.join("tokenizer.json"))
            .map_err(|err| anyhow::anyhow!("Loading tokenizer: {err}"))?;
        let suffix = tokenizer
            .encode(" SVG:", false)
            .map_err(|err| anyhow::anyhow!("Encoding prefix: {err}"))?;
        ensure!(
            suffix.get_ids().len() == 2,
            "Unexpected tokenizer prompt suffix"
        );
        let mut prefix = vec![128815; PREFIX - 2];
        prefix[0] = 0;
        prefix.extend_from_slice(suffix.get_ids());
        let (embeddings, offset) = npy(
            &full.join("embed_tokens.weight.npy"),
            "<f2",
            &[VOCAB, HIDDEN],
            2,
        )?;
        Ok(Self {
            embeddings,
            offset,
            newline: row(&full.join("image_newline.npy"))?,
            end: row(&full.join("view_seperator.npy"))?,
            cos: rope(&decoder.join("cos.npy"))?,
            sin: rope(&decoder.join("sin.npy"))?,
            tokenizer,
            prefix,
        })
    }

    pub fn embedding(&self, id: u32, output: &mut [f32]) -> Result<()> {
        ensure!(
            (id as usize) < VOCAB && output.len() == HIDDEN,
            "Invalid embedding token {id}"
        );
        let start = self.offset + id as usize * HIDDEN * 2;
        for (value, bytes) in output
            .iter_mut()
            .zip(self.embeddings[start..][..HIDDEN * 2].as_chunks::<2>().0)
        {
            *value = fp16(bytes);
        }
        Ok(())
    }

    pub fn assemble(&self, vision: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            vision.len() == 32 * 32 * HIDDEN,
            "Unexpected vision projection size"
        );
        let mut hidden = vec![0.0; HIDDEN];
        self.embedding(self.prefix[0], &mut hidden)?;
        hidden.reserve_exact((PREFIX - 1) * HIDDEN);
        for grid_row in vision.as_chunks::<{ 32 * HIDDEN }>().0 {
            hidden.extend_from_slice(grid_row);
            hidden.extend_from_slice(&self.newline);
        }
        hidden.extend_from_slice(&self.end);
        for &id in &self.prefix[PREFIX - 2..] {
            let start = hidden.len();
            hidden.resize(start + HIDDEN, 0.0);
            self.embedding(id, &mut hidden[start..])?;
        }
        Ok(hidden)
    }
}
