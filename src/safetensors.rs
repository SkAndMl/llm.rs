use std::{collections::HashMap, error::Error, fs};

type Res<T> = Result<T, Box<dyn Error>>;

pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct SafeTensors {
    tensors: HashMap<String, TensorInfo>,
    data: Vec<u8>,
}

impl SafeTensors {
    pub fn load(path: &str) -> Res<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() < 8 {
            return Err("file too small to be safetensors".into());
        }

        let header_len = u64::from_le_bytes(bytes[0..8].try_into()?) as usize;
        let header_end = 8 + header_len;
        if bytes.len() < header_end {
            return Err(format!("header length {header_len} exceeds file size").into());
        }

        let header: serde_json::Value = serde_json::from_slice(&bytes[8..header_end])?;
        let obj = header.as_object().ok_or("headers is not a JSON object")?;

        let mut tensors = HashMap::new();
        for (name, info) in obj {
            if name == "__metadata__" {
                continue;
            }

            let dtype = info["dtype"].as_str().ok_or("missing dtype")?.to_string();
            let shape = info["shape"]
                .as_array()
                .ok_or("missing shape")?
                .iter()
                .map(|v| v.as_u64().map(|n| n as usize).ok_or("bad shape entry"))
                .collect::<Result<Vec<usize>, _>>()?;
            let offsets = info["data_offsets"]
                .as_array()
                .ok_or("missing data_offsets")?;
            let start = offsets[0].as_u64().ok_or("bad offset")? as usize;
            let end = offsets[1].as_u64().ok_or("bad offset")? as usize;

            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }

        let data = bytes[header_end..].to_vec();
        Ok(SafeTensors { tensors, data })
    }

    pub fn names(&self) -> impl Iterator<Item = &String> {
        self.tensors.keys()
    }

    pub fn get(&self, name: &str) -> Res<(Vec<f32>, &[usize])> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("no tensor named {name}"))?;
        if info.dtype != "F32" {
            return Err(format!("{name}: expected F32, got {}", info.dtype).into());
        }

        let raw = &self.data[info.start..info.end];
        let values: Vec<f32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();

        let expected: usize = info.shape.iter().product();
        if values.len() != expected {
            return Err(
                format!("{name}: {} values but shape says {expected}", values.len()).into(),
            );
        }
        Ok((values, &info.shape))
    }
}

pub fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);

    let mut out = vec![0.0; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = w[r * cols + c];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // builds a tiny valid safetensors file by hand
    fn write_fake(path: &str) {
        let header = r#"{"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},"b":{"dtype":"F32","shape":[2],"data_offsets":[24,32]},"__metadata__":{"format":"pt"}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        for v in [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        fs::write(path, bytes).unwrap();
    }

    #[test]
    fn reads_fake_file() {
        let path = std::env::temp_dir().join("fake.safetensors");
        let path = path.to_str().unwrap();
        write_fake(path);

        let st = SafeTensors::load(path).unwrap();
        let (a, shape) = st.get("a").unwrap();
        assert_eq!(shape, &[2, 3]);
        assert_eq!(a, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let (b, _) = st.get("b").unwrap();
        assert_eq!(b, vec![10.0, 20.0]);
        assert!(st.get("missing").is_err());
    }

    #[test]
    fn missing_file_is_err() {
        assert!(SafeTensors::load("nope.safetensors").is_err());
    }

    #[test]
    fn transpose_2x3() {
        assert_eq!(
            transpose(&[1., 2., 3., 4., 5., 6.], 2, 3),
            vec![1., 4., 2., 5., 3., 6.]
        );
    }
}
