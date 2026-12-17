//! Formatting a conversation with the template in the model file.

use minijinja::syntax::SyntaxConfig;
use minijinja::{Environment, ErrorKind, Value, context};
use varangian_core::{Error, Result};

/// Who wrote a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Instructions for the model. Only allowed as the first message.
    System,
    /// The person, or the program speaking for them.
    User,
    /// The model.
    Assistant,
}

impl Role {
    /// Its name in templates.
    fn name(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

/// One message of a conversation.
#[derive(Clone, PartialEq, Eq)]
pub struct Message {
    /// Who wrote it.
    pub role: Role,
    /// Its text.
    pub content: String,
}

impl Message {
    /// A message from `role`.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self { role, content: content.into() }
    }
}

/// Leaves out the text, so that a logged message does not reveal it.
impl std::fmt::Debug for Message {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Message")
            .field("role", &self.role)
            .field("content", &format_args!("{} bytes", self.content.len()))
            .finish()
    }
}

const NAME: &str = "chat";
/// The template comes from the model file, so it must not be able to run
/// forever. A message takes a few hundred steps.
const STEPS: u64 = 50_000_000;

pub struct ChatTemplate {
    environment: Environment<'static>,
}

impl ChatTemplate {
    pub fn new(source: &str) -> Result<Self> {
        let invalid = |e: minijinja::Error| {
            Error::InvalidFile(format!(
                "the chat template, line {}: {}",
                e.line().unwrap_or(0),
                e.kind()
            ))
        };
        // Model publishers write templates for these two Jinja settings.
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build()
            .map_err(invalid)?;
        let mut environment = Environment::new();
        environment.set_syntax(syntax);
        environment.set_fuel(Some(STEPS));
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function(
            "raise_exception",
            |message: String| -> std::result::Result<(), _> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, message))
            },
        );
        environment.add_template_owned(NAME, source.to_owned()).map_err(invalid)?;
        Ok(Self { environment })
    }

    /// `reply` adds the start of the model's next message.
    pub fn render(&self, messages: &[Message], thinking: bool, reply: bool) -> Result<String> {
        let messages: Value = messages
            .iter()
            .map(|m| Value::from_pairs([("role", m.role.name()), ("content", &m.content)]))
            .collect();
        let render = || {
            self.environment.get_template(NAME)?.render(context! {
                messages,
                add_generation_prompt => reply,
                enable_thinking => thinking,
            })
        };
        // The message was written by the template's author and does not repeat
        // the conversation. Other details might, so they are left out.
        render().map_err(|e| match e.kind() {
            ErrorKind::InvalidOperation => Error::Template(e.detail().unwrap_or("").to_owned()),
            kind => Error::Template(format!("line {}: {kind}", e.line().unwrap_or(0))),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use testkit::tiny::CHAT_TEMPLATE;

    /// The expected text comes from Jinja2.
    #[test]
    fn conversations_match_the_original_template_language() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let template = ChatTemplate::new(CHAT_TEMPLATE).unwrap();
        let mut count = 0;
        for entry in std::fs::read_dir(root.join("xtask/prompts/conversations")).unwrap() {
            let path = entry.unwrap().path();
            let messages = testkit::conversation(&path);
            let messages: Vec<Message> = messages
                .into_iter()
                .map(|(role, content)| {
                    let roles = [Role::System, Role::User, Role::Assistant];
                    Message::new(*roles.iter().find(|r| r.name() == role).unwrap(), content)
                })
                .collect();
            for (thinking, name) in [(false, "plain"), (true, "thinking")] {
                let name = format!("{}.{name}.txt", path.file_stem().unwrap().to_str().unwrap());
                let expected = root.join("testkit/expected/conversations").join(&name);
                let expected = std::fs::read_to_string(expected).unwrap();
                assert_eq!(template.render(&messages, thinking, true).unwrap(), expected, "{name}");
                count += 1;
            }
        }
        assert_eq!(count, 12);
    }

    #[test]
    fn a_refusal_gives_the_reason() {
        let t = ChatTemplate::new(CHAT_TEMPLATE).unwrap();
        let refused = |messages: &[Message]| match t.render(messages, false, true) {
            Err(Error::Template(m)) => m,
            other => panic!("{other:?}"),
        };
        assert_eq!(refused(&[]), "No messages provided.");
        let user = Message::new(Role::User, "hi");
        let system = Message::new(Role::System, "late");
        assert!(refused(&[user.clone(), system]).contains("beginning"));
        assert!(refused(&[Message::new(Role::Assistant, "hi")]).contains("No user query"));
    }

    #[test]
    fn bad_templates_are_refused() {
        assert!(matches!(ChatTemplate::new("{% if %}"), Err(Error::InvalidFile(_))));
        let endless = ChatTemplate::new(
            "{% for a in range(10000) %}{% for b in range(10000) %}{{ b }}{% endfor %}{% endfor %}",
        )
        .unwrap();
        assert!(endless.render(&[], false, true).is_err());
    }

    #[test]
    fn debug_output_hides_the_text() {
        let m = format!("{:?}", Message::new(Role::User, "secret"));
        assert!(!m.contains("secret") && m.contains("6 bytes"), "{m}");
    }
}
