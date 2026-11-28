use rand::{rngs::StdRng, SeedableRng};
use tensor::Tensor;
use train::{
    layers::{Block, Layer, Linear, Sequential},
    Var,
};

fn names(params: Vec<(String, Var)>) -> Vec<String> {
    params.into_iter().map(|(n, _)| n).collect()
}

#[test]
fn test_block_param_names() {
    let block = Block::new(8, 2, 1, 1e-5, &mut StdRng::seed_from_u64(0));
    let names = names(block.params());
    assert_eq!(names.len(), 12);
    assert_eq!(names[0], "ln_1.weight");
    assert!(names.contains(&"attn.c_attn.bias".to_string()));
    assert!(names.contains(&"mlp.c_proj.weight".to_string()));
    assert!(format!("{block:?}").starts_with("Block { ln_1: LayerNorm {"));
}

// a layer the library doesn't know about
#[derive(Debug)]
struct Scale(f32);

impl Layer for Scale {
    fn forward(&self, x: &Var) -> Var {
        x * self.0
    }

    fn collect_params(&self, _prefix: &str, _out: &mut Vec<(String, Var)>) {}
}

#[test]
fn test_sequential_any_layer() {
    let mut rng = StdRng::seed_from_u64(1);
    let linear = Linear::new(3, 2, true, 0.5, &mut rng);
    let x = Var::constant(Tensor::randn(&[4, 3], 1.0, &mut rng));
    let expected = linear.forward(&x).value().clone() * 2.0;

    let mut stack = Sequential::new();
    stack.push("proj", linear);
    stack.push("double", Scale(2.0));
    assert_eq!(stack.len(), 2);
    assert_eq!(stack.forward(&x).value().data(), expected.data());

    // param names get the name given to push
    assert_eq!(names(stack.params()), ["proj.weight", "proj.bias"]);
    let layer_names: Vec<&str> = stack.iter().map(|(n, _)| n).collect();
    assert_eq!(layer_names, ["proj", "double"]);
}
