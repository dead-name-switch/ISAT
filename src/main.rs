use rand::Rng;

struct Weights {
    b1: f64,
    b2: f64,
    b_out: f64,
    learning_rate: f64,
    w1: f64,
    w2: f64,
    w3: f64,
    w4: f64,
    w5: f64,
    w6: f64,
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn sig_v(out: f64) -> f64 {
    out * (1.0 - out)
}

fn forward_pass(input1: f64, input2: f64, w: &Weights, target: f64) -> (f64, f64, f64, f64) {
    let h1_out = sig((input1 * w.w1) + (input2 * w.w3));
    let h2_out = sig((input1 * w.w2) + (input2 * w.w4));
    let out = sig((h1_out * w.w5) + (h2_out * w.w6));
    (out, target - out, h1_out, h2_out)
}

fn builder(i1: f64, i2: f64, weights: &mut Weights, target: f64) {
    let (y_out, error, h1out, h2out) = forward_pass(i1, i2, &weights, target);
    let d_y = error * sig_v(y_out);
    let d_h1 = sig_v(h1out) * (d_y) * (weights.w5);
    let d_h2 = sig_v(h2out) * (d_y) * (weights.w6);
    weights.w1 = weights.w1 + (weights.learning_rate * d_h1 * i1);
    weights.w2 = weights.w2 + (weights.learning_rate * d_h2 * i1);
    weights.w3 = weights.w3 + (weights.learning_rate * d_h1 * i2);
    weights.w4 = weights.w4 + (weights.learning_rate * d_h2 * i2);
    weights.w5 = weights.w5 + (weights.learning_rate * d_y * h1out);
    weights.w6 = weights.w6 + (weights.learning_rate * d_y * h2out);
}

fn main() {
    let mut rng = rand::thread_rng();

    // Initialize random weights between -1.0 and 1.0
    let mut weights = Weights {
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

    // Training loop (e.g., 10,000 epochs)
    for _ in 0..10000 {
        for i in 0..4 {
            builder(inputs[i][0], inputs[i][1], &mut weights, targets[i]);
        }
    }

    // Verification: Print the predictions after training
    println!("\n--- Final Predictions ---");
    for i in 0..4 {
        let (prediction, _, _, _) = forward_pass(inputs[i][0], inputs[i][1], &weights, targets[i]);
        println!(
            "Input: [{}, {}] -> Prediction: {:.4} (Target: {})",
            inputs[i][0], inputs[i][1], prediction, targets[i]
        );
    }
}
