// Tokenize a .parquet (FineWeb-Edu, "text" column) or .txt (TinyStories) file with the
// GPT-2 BPE into a flat file of little-endian u16 token ids. Every document is prefixed
// with the <|endoftext|> token (50256)
//
// usage: tokenize <input.parquet|input.txt> <output.bin>

use anyhow::{anyhow, bail, Result};
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::RowAccessor;
use rayon::prelude::*;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};
use tiktoken_rs::{r50k_base, CoreBPE};

const EOT: u16 = 50256;
const CHUNK_DOCS: usize = 20_000;

// Tokenize a chunk of documents in parallel and append them to the output
fn flush(bpe: &CoreBPE, docs: &mut Vec<String>, out: &mut impl Write, total: &mut u64) -> Result<()> {
    let encoded: Vec<Vec<u8>> = docs
        .par_iter()
        .map(|d| {
            let toks = bpe.encode_ordinary(d);
            let mut bytes = Vec::with_capacity(2 * (toks.len() + 1));
            bytes.extend_from_slice(&EOT.to_le_bytes());
            for t in toks {
                bytes.extend_from_slice(&(t as u16).to_le_bytes());
            }
            bytes
        })
        .collect();
    for b in &encoded {
        out.write_all(b)?;
        *total += (b.len() / 2) as u64;
    }
    docs.clear();
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        bail!("usage: tokenize <input.parquet|input.txt> <output.bin>");
    }
    let (inp, outp) = (&args[1], &args[2]);
    if Path::new(outp).exists() {
        println!("{outp} already exists, skipping");
        return Ok(());
    }
    if let Some(parent) = Path::new(outp).parent() {
        std::fs::create_dir_all(parent)?;
    }

    let bpe = r50k_base()?; // GPT-2 vocabulary (50257 tokens), bundled with tiktoken-rs
    let tmp = format!("{outp}.tmp");
    let mut out = BufWriter::new(File::create(&tmp)?);
    let mut docs: Vec<String> = Vec::with_capacity(CHUNK_DOCS);
    let (mut total, mut n_docs) = (0u64, 0usize);

    if inp.ends_with(".parquet") {
        let reader = SerializedFileReader::new(File::open(inp)?)?;
        let col = reader
            .metadata()
            .file_metadata()
            .schema_descr()
            .root_schema()
            .get_fields()
            .iter()
            .position(|f| f.name() == "text")
            .ok_or_else(|| anyhow!("no `text` column in {inp}"))?;
        for row in reader.get_row_iter(None)? {
            let row = row?;
            docs.push(row.get_string(col)?.clone());
            n_docs += 1;
            if docs.len() >= CHUNK_DOCS {
                flush(&bpe, &mut docs, &mut out, &mut total)?;
                eprintln!("{n_docs} docs, {:.1}M tokens", total as f64 / 1e6);
            }
        }
    } else {
        // TinyStories: stories separated by the literal string <|endoftext|>
        let text = std::fs::read_to_string(inp)?;
        for doc in text.split("<|endoftext|>") {
            let doc = doc.trim();
            if doc.is_empty() {
                continue;
            }
            docs.push(doc.to_string());
            n_docs += 1;
            if docs.len() >= CHUNK_DOCS {
                flush(&bpe, &mut docs, &mut out, &mut total)?;
                eprintln!("{n_docs} docs, {:.1}M tokens", total as f64 / 1e6);
            }
        }
    }
    flush(&bpe, &mut docs, &mut out, &mut total)?;
    out.flush()?;
    drop(out);
    std::fs::rename(&tmp, outp)?;
    println!("{outp}: {n_docs} docs, {total} tokens");
    Ok(())
}
