use qw3n_rs::backend::{Backend, DevicePreference, WeightMatrix};
use qw3n_rs::formats::gguf::GgmlType;

#[test]
fn cpu_and_gpu_compute_parity() {
    let cpu = Backend::new(DevicePreference::Cpu).unwrap();
    let Ok(gpu) = Backend::new(DevicePreference::Gpu) else {
        eprintln!("No GPU available; skipping GPU parity test");
        return;
    };
    eprintln!("Testing GPU parity on: {}", gpu.name());

    let check = |name: &str, a: &[f32], b: &[f32], tol: f32| {
        assert_eq!(a.len(), b.len(), "{name}: length mismatch");
        let max_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= tol,
            "{name}: CPU/GPU mismatch max_diff={max_diff} (tol={tol})"
        );
        eprintln!("  [PASS] {name}: max_diff={max_diff:.2e}");
    };
    let check_cos = |name: &str, a: &[f32], b: &[f32], min_cos: f64| {
        assert_eq!(a.len(), b.len(), "{name}: length mismatch");
        let dot: f64 = a.iter().zip(b.iter()).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&y| (y as f64).powi(2)).sum::<f64>().sqrt();
        let cos = dot / (na * nb + 1e-12);
        assert!(cos >= min_cos, "{name}: cos={cos:.6} < {min_cos}");
        eprintln!("  [PASS] {name}: cos={cos:.6}");
    };

    // 1. F32 matvec (m=1) & matmul (m=17)
    for (m, n, k) in [(1, 128, 512), (17, 128, 512)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i as f32) * 0.11).sin()).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.07).cos()).collect();
        let w_cpu = WeightMatrix::new(n, k, w.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::new(n, k, w, &gpu).unwrap();
        check(
            &format!("f32_linear({m}x{n}x{k})"),
            &cpu.linear(&x, &w_cpu, None, m),
            &gpu.linear(&x, &w_gpu, None, m),
            1e-3,
        );
    }

    // 2. Q4_0 & Q8_0 quantized matvec parity
    for (qtype, blk_bytes) in [(GgmlType::Q4_0, 18usize), (GgmlType::Q8_0, 34usize)] {
        let (n, k) = (128usize, 512usize);
        let row_bytes = qtype.row_bytes(k);
        let mut raw = vec![0u8; n * row_bytes];
        for (i, b) in raw.iter_mut().enumerate() {
            let off = i % blk_bytes;
            *b = match off {
                0 => 0x00,
                1 => 0x38,
                _ => ((i * 37 + 13) & 0xFF) as u8,
            };
        }
        let w_cpu = WeightMatrix::from_quantized(n, k, qtype, raw.clone(), &cpu).unwrap();
        let w_gpu = WeightMatrix::from_quantized(n, k, qtype, raw, &gpu).unwrap();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.05).sin()).collect();
        check_cos(
            &format!("{qtype:?}_matvec({n}x{k})"),
            &cpu.linear(&x, &w_cpu, None, 1),
            &gpu.linear(&x, &w_gpu, None, 1),
            0.9995,
        );
    }

    // 3. SwiGLU MLP parity
    {
        let (m, h, inter) = (4usize, 128usize, 256usize);
        let x: Vec<f32> = (0..m * h).map(|i| ((i as f32) * 0.09).sin()).collect();
        let g: Vec<f32> = (0..inter * h).map(|i| ((i as f32) * 0.03).cos() * 0.1).collect();
        let u: Vec<f32> = (0..inter * h).map(|i| ((i as f32) * 0.05).sin() * 0.1).collect();
        let d: Vec<f32> = (0..h * inter).map(|i| ((i as f32) * 0.07).cos() * 0.1).collect();
        let gc = WeightMatrix::new(inter, h, g.clone(), &cpu).unwrap();
        let uc = WeightMatrix::new(inter, h, u.clone(), &cpu).unwrap();
        let dc = WeightMatrix::new(h, inter, d.clone(), &cpu).unwrap();
        let gg = WeightMatrix::new(inter, h, g, &gpu).unwrap();
        let ug = WeightMatrix::new(inter, h, u, &gpu).unwrap();
        let dg = WeightMatrix::new(h, inter, d, &gpu).unwrap();
        check(
            "swiglu_mlp",
            &cpu.mlp_geglu(&x, &gc, &uc, &dc, m, true),
            &gpu.mlp_geglu(&x, &gg, &ug, &dg, m, true),
            1e-3,
        );
    }
}
