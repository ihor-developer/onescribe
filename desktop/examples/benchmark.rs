#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    use anyhow::{Context, bail, ensure};
    use onescribe::{Model, audio, npu::Engine};
    use std::{env, time::Instant};

    let mut args = env::args().skip(1);
    let file = args
        .next()
        .context("Usage: benchmark WAV [calibrated|original] [runs]")?;
    let model = match args.next().as_deref() {
        Some("original") => Model::Original,
        Some("calibrated") | None => Model::Calibrated,
        Some(value) => bail!("Unknown model {value}"),
    };
    let runs = args
        .next()
        .map(|n| n.parse::<usize>())
        .transpose()?
        .unwrap_or(11);
    ensure!(runs > 0, "Provide at least one measured run");
    let mut reader = hound::WavReader::open(file)?;
    let spec = reader.spec();
    let samples = if spec.sample_format == hound::SampleFormat::Float {
        reader.samples::<f32>().collect::<Result<Vec<_>, _>>()?
    } else {
        let scale = (1_u64 << (spec.bits_per_sample - 1)) as f32;
        reader
            .samples::<i32>()
            .map(|sample| sample.map(|x| x as f32 / scale))
            .collect::<Result<Vec<_>, _>>()?
    };
    let mono = samples
        .chunks_exact(spec.channels as usize)
        .map(|frame| frame.iter().sum::<f32>() / f32::from(spec.channels))
        .collect();
    let samples = audio::resample(mono, spec.sample_rate);
    let start = Instant::now();
    let mut engine = Engine::load(model)?;
    println!(
        "Load: {:.3} s · {:?}",
        start.elapsed().as_secs_f64(),
        engine.devices()
    );
    let start = Instant::now();
    let text = engine.transcribe(&samples)?;
    println!(
        "First transcription: {:.2} ms · {:?}",
        start.elapsed().as_secs_f64() * 1000.0,
        engine.devices()
    );
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        let result = engine.transcribe(&samples)?;
        times.push(start.elapsed().as_secs_f64() * 1000.0);
        ensure!(result == text, "Transcript changed between runs");
    }
    times.sort_by(f64::total_cmp);
    let median = (times[(runs - 1) / 2] + times[runs / 2]) / 2.0;
    let p90 = times[(runs * 9).div_ceil(10) - 1];
    let seconds = samples.len() as f64 / f64::from(audio::RATE);
    println!(
        "{seconds:.2} s audio · {median:.2} ms median · {p90:.2} ms p90 · {:.2}× realtime",
        seconds * 1000.0 / median
    );
    println!("{text}");
    Ok(())
}

#[cfg(not(windows))]
fn main() {
    eprintln!("This workspace's NPU backend is available on Windows.");
}
