//! The `inertia` configuration section.

use super::Section;

/// Inertia server-side rendering and DevTools.
///
/// [`Inertia::from_env`] reads the section from the environment. Needs the `inertia` feature.
#[derive(Debug, Clone, PartialEq, Eq, Section)]
pub struct Inertia {
    /// Whether pages are rendered on the server. While the Vite dev server runs, Vite renders
    /// them. Otherwise, `bootstrap/ssr/app.js` renders them.
    #[env("INERTIA_SSR", default = false)]
    pub ssr: bool,
    /// The URL of the SSR server that renders the built bundle, such as a sidecar container's
    /// `http://ssr:13714`.
    #[env("INERTIA_SSR_URL", default = "http://127.0.0.1:13714")]
    pub ssr_url: String,
    /// Whether to record Inertia requests for DevTools in the local environment on loopback.
    #[env("INERTIA_DEVTOOLS_ENABLED", default = false)]
    pub devtools: bool,
    /// Hosts besides loopback, separated by commas, that DevTools also records in the local
    /// environment, such as a tunnel's or a remote development environment's. `*.example.com`
    /// matches every subdomain of `example.com`.
    #[env("INERTIA_DEVTOOLS_HOSTS", separator = ",")]
    pub devtools_hosts: Vec<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Env;

    #[test]
    fn the_ssr_url_is_read_from_the_environment() {
        assert_eq!(Inertia::from_env(&Env::default()).ssr_url, "http://127.0.0.1:13714");

        let inertia = Inertia::from_env(&Env::from_iter([("INERTIA_SSR_URL", "http://ssr:13714")]));

        assert_eq!(inertia.ssr_url, "http://ssr:13714");
    }
}
