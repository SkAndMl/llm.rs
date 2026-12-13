use llm::safetensors::SafeTensors;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let st = SafeTensors::load("model.safetensors")?;

    let mut names: Vec<_> = st.names().collect();
    names.sort();
    for n in names {
        let (_, shape) = st.get(n)?;
        println!("{n:40} {shape:?}");
    }

    Ok(())
}
