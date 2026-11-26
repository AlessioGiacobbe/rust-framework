//! Agent Skills served through the `io.modelcontextprotocol/skills` extension, read by rmcp's
//! `SkillCatalog`.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use http::request::Parts;
use rmcp::handler::server::skill_catalog::SkillCatalog;
use rmcp::model::{GetSkillResult, ReadResourceDirectoryResult, ReadResourceResult, Skill};

use super::extract::{Extracts, allowed};
use super::primitives::When;
use crate::Result;

/// A skill directory registered with [`Server::skills`](super::Server::skills) or
/// [`Server::skill`](super::Server::skill).
#[derive(Clone)]
pub struct SkillEntry {
    pub(crate) directory: PathBuf,
    pub(crate) single: bool,
    pub(crate) when: Option<When>,
}

impl std::fmt::Debug for SkillEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillEntry")
            .field("directory", &self.directory)
            .field("single", &self.single)
            .finish_non_exhaustive()
    }
}

impl SkillEntry {
    pub(crate) fn new(directory: PathBuf, single: bool) -> Self {
        Self {
            directory,
            single,
            when: None,
        }
    }

    /// Serves the skills only to callers for whom `condition` returns `true`. The condition is
    /// an async function whose arguments are extractors.
    pub fn when<T, F: Extracts<T, bool>>(&mut self, condition: F) -> &mut Self {
        self.when = Some(Arc::new(move |parts| condition.__call(parts)));
        self
    }
}

pub(crate) struct Loaded {
    catalog: Arc<SkillCatalog>,
    /// Whether to read the directory again on each request, in debug mode, so edits show
    /// without a restart.
    reload: bool,
    /// The URI prefix of the one skill that [`Server::skill`](super::Server::skill) serves.
    prefix: Option<String>,
    when: Option<When>,
}

impl Loaded {
    async fn catalog(&self) -> &SkillCatalog {
        if self.reload {
            let catalog = Arc::clone(&self.catalog);
            // Reading the directory blocks, so it runs off the async workers...
            let reloaded = tokio::task::spawn_blocking(move || catalog.reload()).await;
            if let Ok(Err(error)) = reloaded {
                crate::foundation::telemetry::logging(&error, || {
                    tracing::warn!(%error, "the MCP skills couldn't be read again");
                });
            }
        }

        &self.catalog
    }
}

#[derive(Default)]
pub(crate) struct Skills(Vec<Loaded>);

impl Skills {
    /// Loads every registered directory, and fails when one can't be read or holds a skill that
    /// doesn't load.
    pub(crate) fn load(
        entries: &[SkillEntry],
        resources: &Path,
        debug: bool,
    ) -> std::result::Result<Self, Vec<String>> {
        let mut problems = Vec::new();
        let mut loaded = Vec::new();
        for entry in entries {
            let directory = resources.join(&entry.directory);
            let (root, prefix) = if entry.single {
                let Some(name) = directory.file_name().and_then(|name| name.to_str()) else {
                    problems.push(format!("`{}` isn't a skill directory", directory.display()));
                    continue;
                };
                let parent = directory.parent().unwrap_or(&directory).to_owned();
                (parent, Some(format!("skill://{name}/")))
            } else {
                (directory.clone(), None)
            };
            let catalog = match SkillCatalog::from_dir(&root) {
                Ok(catalog) => catalog,
                Err(error) => {
                    problems.push(format!(
                        "the skills in `{}` can't be read: {error}",
                        directory.display()
                    ));
                    continue;
                }
            };
            let served: Vec<String> = catalog.skills().iter().map(|skill| skill.uri.clone()).collect();
            let expected = if entry.single {
                if directory.join("SKILL.md").is_file() {
                    vec![format!("{}SKILL.md", prefix.as_deref().unwrap_or_default())]
                } else {
                    problems.push(format!("`{}` has no `SKILL.md`", directory.display()));
                    continue;
                }
            } else {
                skill_uris(&directory, &mut problems)
            };
            for uri in expected {
                if !served.contains(&uri) {
                    problems.push(format!(
                        "the skill `{uri}` in `{}` didn't load; the warning in the log says why",
                        directory.display()
                    ));
                }
            }
            loaded.push(Loaded {
                catalog: Arc::new(catalog),
                reload: debug,
                prefix,
                when: entry.when.clone(),
            });
        }

        let mut uris: Vec<String> = loaded.iter().flat_map(Loaded::uris).collect();
        uris.sort();
        for pair in uris.windows(2) {
            if pair[0] == pair[1] {
                problems.push(format!("two skills of the server are at `{}`", pair[0]));
            }
        }

        if problems.is_empty() {
            Ok(Self(loaded))
        } else {
            Err(problems)
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    async fn visible(&self, parts: &Parts) -> Result<Vec<&Loaded>> {
        let mut visible = Vec::new();
        for loaded in &self.0 {
            if allowed(loaded.when.as_ref(), parts).await? {
                visible.push(loaded);
            }
        }

        Ok(visible)
    }

    pub(crate) async fn list(&self, parts: &Parts) -> Result<Vec<Skill>> {
        let mut skills = Vec::new();
        for loaded in self.visible(parts).await? {
            skills.extend(
                loaded
                    .catalog()
                    .await
                    .skills()
                    .into_iter()
                    .filter(|skill| loaded.serves(&skill.uri)),
            );
        }

        Ok(skills)
    }

    /// The answer to `skills/get`, or `None` when no visible skill is at `uri`.
    pub(crate) async fn get(&self, parts: &Parts, uri: &str) -> Result<Option<GetSkillResult>> {
        for loaded in self.visible(parts).await? {
            if loaded.serves(uri)
                && let Ok(result) = loaded.catalog().await.get_skill(uri)
            {
                return Ok(Some(result));
            }
        }

        Ok(None)
    }

    /// The `SKILL.md` resources, for `resources/list`.
    pub(crate) async fn resources(&self, parts: &Parts) -> Result<Vec<rmcp::model::Resource>> {
        let mut resources = Vec::new();
        for loaded in self.visible(parts).await? {
            resources.extend(
                loaded
                    .catalog()
                    .await
                    .resources()
                    .into_iter()
                    .filter(|resource| loaded.serves(&resource.uri)),
            );
        }

        Ok(resources)
    }

    pub(crate) async fn read(&self, parts: &Parts, uri: &str) -> Result<Option<ReadResourceResult>> {
        for loaded in self.visible(parts).await? {
            if loaded.serves(uri)
                && let Some(result) = loaded.catalog().await.read_resource(uri)
            {
                return Ok(Some(result));
            }
        }

        Ok(None)
    }

    pub(crate) async fn directory(&self, parts: &Parts, uri: &str) -> Result<Option<ReadResourceDirectoryResult>> {
        for loaded in self.visible(parts).await? {
            if loaded.serves(uri)
                && let Ok(result) = loaded.catalog().await.read_resource_directory(uri)
            {
                return Ok(Some(result));
            }
        }

        Ok(None)
    }

    pub(crate) fn names(&self) -> Vec<(String, String)> {
        self.0
            .iter()
            .flat_map(|loaded| {
                loaded
                    .catalog
                    .skills()
                    .into_iter()
                    .filter(|skill| loaded.serves(&skill.uri))
                    .map(|skill| (skill.name().to_owned(), skill.uri.clone()))
            })
            .collect()
    }
}

impl Loaded {
    fn serves(&self, uri: &str) -> bool {
        self.prefix
            .as_ref()
            .is_none_or(|prefix| uri.starts_with(prefix.as_str()))
    }

    fn uris(&self) -> Vec<String> {
        self.catalog
            .skills()
            .into_iter()
            .map(|skill| skill.uri)
            .filter(|uri| self.serves(uri))
            .collect()
    }
}

/// The URIs of the skills below `root`: every directory that holds a `SKILL.md`, skipping hidden
/// entries.
fn skill_uris(root: &Path, problems: &mut Vec<String>) -> Vec<String> {
    fn walk(directory: &Path, relative: &str, uris: &mut Vec<String>, problems: &mut Vec<String>) {
        let Ok(entries) = std::fs::read_dir(directory) else {
            return;
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            if name == "SKILL.md" && relative.is_empty() {
                problems.push(format!(
                    "`{}` is a skill itself: register it with `server.skill(..)`, or move it into a directory",
                    path.display()
                ));
            } else if name == "SKILL.md" {
                uris.push(format!("skill://{relative}/SKILL.md"));
            } else if path.is_dir() && !path.is_symlink() {
                let relative = if relative.is_empty() {
                    name
                } else {
                    format!("{relative}/{name}")
                };
                walk(&path, &relative, uris, problems);
            }
        }
    }

    let mut uris = Vec::new();
    walk(root, "", &mut uris, problems);
    uris
}
