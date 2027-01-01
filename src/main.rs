fn main() {
    if let Err(e) = qw3n_rs::cli::run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
