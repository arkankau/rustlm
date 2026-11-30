// openai's gpt-2 run by this crate vs the official tools: token ids from tiktoken, logits
// and greedy text from hugging face transformers (fixtures from
// scripts/gen_gpt2_reference.py). needs models/gpt2, skips itself otherwise
mod common;

use std::{fs, path::Path};

use infer::{checkpoint, Generator, Logits, Sampler};
use rand::{rngs::StdRng, SeedableRng};
use serde::Deserialize;
use tensor::safetensors;

#[derive(Deserialize)]
struct TokenCase {
    text: String,
    ids: Vec<usize>,
}

#[derive(Deserialize)]
struct PromptCase {
    text: String,
    ids: Vec<usize>,
    greedy: Vec<usize>,
}

fn fixture(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

#[test]
fn test_tokenizer_matches_tiktoken() {
    let Some(dir) = common::downloaded_model("gpt2") else {
        return;
    };
    let config = checkpoint::load_config(&dir).unwrap();
    let tok = checkpoint::load_tokenizer(&dir, &config).unwrap();
    let cases: Vec<TokenCase> = serde_json::from_str(&fixture("gpt2_tokens.json")).unwrap();
    assert!(cases.len() > 20);
    for case in &cases {
        let ids = tok.encode(&case.text).unwrap();
        assert_eq!(ids, case.ids, "encode({:?})", case.text);
        assert_eq!(tok.decode(&ids), case.text);
    }
}

#[test]
fn test_logits_and_greedy_text_match_hugging_face() {
    let Some(dir) = common::downloaded_model("gpt2") else {
        return;
    };
    let (model, tok) = checkpoint::load(&dir).unwrap();
    let prompts: Vec<PromptCase> = serde_json::from_str(&fixture("gpt2_prompts.json")).unwrap();
    let mut want_logits = safetensors::load(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gpt2_logits.safetensors"),
    )
    .unwrap();
    for (i, case) in prompts.iter().enumerate() {
        assert_eq!(tok.encode(&case.text).unwrap(), case.ids);

        let got = model.forward(&case.ids, &mut model.new_cache(), Logits::Last);
        let want = want_logits.take(&format!("prompt{i}")).unwrap();
        let worst = got
            .data()
            .iter()
            .zip(want.data())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        eprintln!("{:?}: logits max abs diff {worst:.2e}", case.text);
        // logits are around -100, so this is ~1e-6 relative
        assert!(worst < 1e-3, "{:?}: logits differ by {worst}", case.text);

        let greedy: Vec<usize> = Generator::new(
            &model,
            &case.ids,
            Sampler::greedy(),
            StdRng::seed_from_u64(0),
        )
        .take(case.greedy.len())
        .collect();
        assert_eq!(
            greedy,
            case.greedy,
            "{:?}: we wrote {:?}, hugging face wrote {:?}",
            case.text,
            tok.decode(&greedy),
            tok.decode(&case.greedy)
        );
    }
}
