use std::collections::BTreeMap;

use tensor::{
    safetensors::{deserialize, serialize},
    Tensor,
};

// builds a file with one tensor "x" by hand
fn file_with(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(data);
    bytes
}

#[test]
fn test_roundtrip() {
    let a = Tensor::new(vec![1.0, -2.5, 3.25, 4.0, 5.0, 6.0], &[2, 3]);
    let b = Tensor::new(vec![7.0], &[1]);
    let meta = BTreeMap::from([("format".to_string(), "pt".to_string())]);
    let bytes = serialize(&[("h.0.weight", &a), ("bias", &b)], &meta);

    // tensor data has to start 8-byte aligned
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap());
    assert_eq!(header_len % 8, 0);

    let mut st = deserialize(&bytes).unwrap();
    assert_eq!(st.metadata, meta);
    assert_eq!(st.take("h.0.weight").unwrap(), a);
    assert_eq!(st.take("bias").unwrap(), b);
    assert!(st.take("missing").is_err());
}

#[test]
fn test_hand_written_file() {
    let header = br#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    let data: Vec<u8> = [1.5f32, -2.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let st = deserialize(&file_with(header, &data)).unwrap();
    assert_eq!(st.tensors["x"].data(), &[1.5, -2.0]);
}

#[test]
fn test_corrupt_files() {
    assert!(deserialize(&[1, 2, 3]).is_err());

    // shape needs 16 bytes but the offsets only give 8
    let header = br#"{"x":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#;
    assert!(deserialize(&file_with(header, &[0; 8])).is_err());

    let header = br#"{"x":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#;
    let err = deserialize(&file_with(header, &[0; 8])).unwrap_err();
    assert!(err.to_string().contains("F16"));
}
