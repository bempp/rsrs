use std::time::Instant;

const RANK: usize = 16;
const SEED: u64 = 0x5253_5253_5041_0001;

fn cells() -> usize {
    std::env::var("BIEGRID_CELLS").ok().map(|x| x.parse().unwrap()).unwrap_or(100)
}

fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS").unwrap().parse().unwrap()
}

fn points(cells: usize) -> Vec<bempp_octree::Point> {
    let h = 1.0 / cells as f64;
    (0..=cells).flat_map(|iy| (0..=cells).map(move |ix|
        bempp_octree::Point::new([ix as f64 * h, iy as f64 * h, 0.0], 0)
    )).collect()
}

// The regular grid has just (cells+1)^2 distinct coordinate offsets.
fn kernel_table(cells: usize) -> Vec<f64> {
    let h = 1.0 / cells as f64;
    let side = cells + 1;
    let mut result = vec![0.0; side * side];
    for dy in 0..side {
        for dx in 0..side {
            if dx != 0 || dy != 0 {
                result[dy * side + dx] = -((dx as f64 * h).hypot(dy as f64 * h)).ln()
                    / (std::f64::consts::TAU * (side * side) as f64);
            }
        }
    }
    let q = 256;
    let step = 0.5 * h / q as f64;
    for j in 0..q {
        for i in 0..q {
            result[0] -= (((i as f64 + 0.5)*step).hypot((j as f64 + 0.5)*step)).ln()
                / std::f64::consts::TAU;
        }
    }
    result[0] *= 4.0 * step * step;
    result
}

fn entry(table: &[f64], side: usize, row: usize, col: usize) -> f64 {
    table[(row / side).abs_diff(col / side) * side + (row % side).abs_diff(col % side)]
}

fn probe(n: usize) -> Vec<f64> {
    (1..=n).map(|i| (i as f64).sin() + 0.25 * (i as f64).cos()).collect()
}

fn relative(actual: &[f64], reference: &[f64]) -> f64 {
    let error: f64 = actual.iter().zip(reference).map(|(a,b)| (a-b).powi(2)).sum();
    (error / reference.iter().map(|b| b*b).sum::<f64>()).sqrt()
}

fn fingerprints(rows: usize, n: usize, test: impl Fn(usize,usize)->f64,
                sketch: impl Fn(usize,usize)->f64) {
    // Check every random test row at several distinct coordinates. Sketches
    // may differ at roundoff between the batched and vector BLAS calls.
    let mut hash = 0xcbf29ce484222325_u64;
    let mut sum = 0.0;
    for r in 0..rows {
        for col in [0,n/5,n/2,n-1] {
            hash = (hash ^ test(r,col).to_bits()).wrapping_mul(0x100000001b3);
            sum += (1.0 + r as f64 / rows as f64) * sketch(r,col);
        }
    }
    println!("test_signature={hash:016x}\nsketch_signature={sum:.16e}");
}

fn rss_kib(label: &str) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    for (name, key) in [("rss","VmRSS:"),("peak","VmHWM:")] {
        let val = status.lines().find_map(|l| l.strip_prefix(key)).unwrap()
            .split_whitespace().next().unwrap();
        println!("{label}_{name}_kib={val}");
    }
}

fn elapsed(key: &str, start: Instant) {
    println!("{key}_seconds={:.6}", start.elapsed().as_secs_f64());
}

fn read_scalars(path: &std::path::Path, output: &mut [f64]) {
    use std::io::Read;
    let mut file = std::fs::File::open(path).unwrap();
    assert_eq!(file.metadata().unwrap().len(), output.len() as u64 * 8);
    let mut buffer = vec![0u8; 8192 * 8];
    for chunk in output.chunks_mut(8192) {
        let bytes = &mut buffer[..chunk.len() * 8];
        file.read_exact(bytes).unwrap();
        for (target, word) in chunk.iter_mut().zip(bytes.chunks_exact(8)) {
            *target = f64::from_le_bytes(word.try_into().unwrap());
        }
    }
}


fn benchmark_points(cells: usize, suite_cache: bool) -> Vec<bempp_octree::Point> {
    if !suite_cache { return points(cells); }
    let side = cells + 1;
    (0..side*side).map(|i| bempp_octree::Point::new([
        (i / side) as f64 / cells as f64,
        (i % side) as f64 / cells as f64,
        (i & 1) as f64 * 1e-12,
    ], 0)).collect()
}

fn benchmark_kernel(cells: usize, fixture: Option<&std::path::Path>) -> (Vec<f64>, Option<(f64,Vec<f64>)>) {
    let mut table = kernel_table(cells);
    let weights = fixture.map(|path| {
        let scalar = |name| std::fs::read_to_string(path.join(name)).unwrap().trim().parse::<f64>().unwrap();
        table[0] = scalar("diagonal.txt");
        let mut left = vec![0.; (cells+1)*(cells+1)];
        read_scalars(&path.join("left.f64"), &mut left);
        (scalar("alpha.txt"), left)
    });
    (table, weights)
}

fn benchmark_entry(table: &[f64], side: usize, row: usize, col: usize, weights: &Option<(f64, Vec<f64>)>) -> f64 {
    let base = entry(table, side, row, col);
    match weights {
        Some((alpha, left)) => base + alpha * left[row] * left[col],
        None => base,
    }
}
