//! Timestamped stdout logging (systemd journal friendly).

/// Prints `HH:MM:SS message` to stdout.
#[macro_export]
macro_rules! log {
    ($($arg:tt)*) => {
        println!("{} {}", ::chrono::Local::now().format("%H:%M:%S"), format_args!($($arg)*))
    };
}
