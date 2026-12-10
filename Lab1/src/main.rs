use rand::Rng;
mod trainer;

pub struct Weights {
    pub b1: f64,
    pub b2: f64,
    pub b_out: f64,
    pub learning_rate: f64,
    pub w1: f64,
    pub w2: f64,
    pub w3: f64,
    pub w4: f64,
    pub w5: f64,
    pub w6: f64,
}

pub fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

pub fn sig_v(out: f64) -> f64 {
    out * (1.0 - out)
}

pub fn forward_pass(input1: f64, input2: f64, w: &Weights, target: f64) -> (f64, f64, f64, f64) {
    let h1_out = sig((input1 * w.w1) + (input2 * w.w3) + w.b1);
    let h2_out = sig((input1 * w.w2) + (input2 * w.w4) + w.b2);
    let out = sig((h1_out * w.w5) + (h2_out * w.w6) + w.b_out);
    (out, target - out, h1_out, h2_out)
}

fn main() {
    let mut rng = rand::thread_rng();

    let mut weights = Weights {
        b1: rng.gen_range(-1.0..1.0),
        b2: rng.gen_range(-1.0..1.0),
        b_out: rng.gen_range(-1.0..1.0),
        learning_rate: 0.1,
        w1: rng.gen_range(-1.0..1.0),
        w2: rng.gen_range(-1.0..1.0),
        w3: rng.gen_range(-1.0..1.0),
        w4: rng.gen_range(-1.0..1.0),
        w5: rng.gen_range(-1.0..1.0),
        w6: rng.gen_range(-1.0..1.0),
    };

    let inputs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]];
    let targets = [0.0, 1.0, 1.0, 0.0];

    for _ in 0..100000 {
        for i in 0..4 {
            // Call it using the module name
            trainer::builder(inputs[i][0], inputs[i][1], &mut weights, targets[i]);
        }
    }

    println!("\n--- Final Predictions ---");
    for i in 0..4 {
        let (prediction, _, _, _) = forward_pass(inputs[i][0], inputs[i][1], &weights, targets[i]);
        println!(
            "Input: [{}, {}] -> Prediction: {:.4} (Target: {})",
            inputs[i][0], inputs[i][1], prediction, targets[i]
        );
    }
}
