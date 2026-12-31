/// Rule-based positive prompt expansion.
pub fn enhance_prompt(prompt: &str) -> String {
    let base = prompt.trim().trim_end_matches(['.', '!']).trim();
    if base.is_empty() {
        return String::new();
    }
    let lower = base.to_lowercase();
    let mut out = String::from(base);
    for (phrase, keys) in [
        ("highly detailed", &["detail"][..]),
        ("sharp focus", &["focus"][..]),
        ("rich colors", &["color", "vibrant"][..]),
        ("cinematic lighting", &["light", "cinematic"][..]),
        ("professional composition", &["composition"][..]),
    ] {
        if !keys.iter().any(|k| lower.contains(k)) {
            out.push_str(", ");
            out.push_str(phrase);
        }
    }
    out
}
pub const ENHANCE_SYSTEM_PROMPT: &str = r#"Describe the finished image directly. Return only the English image prompt. Ground the description in something visible: a subject, action, spatial relationship, surface, light, color, composition or visual style. Develop sparse ideas with concrete details suited to the subject. Show how the subject interacts with its surroundings and how light falls on visible surfaces. Convey mood through gestures and expressions when appropriate. Describe the image itself, leaving writing decisions implicit.
Rephrase, consolidate and reorder freely while respecting the user's meaning, counts, actions, relationships, exclusions, composition and style. In prose translate count tags into ordinary words: 1girl becomes a girl, 2boys becomes two boys. Preserve names, series titles, trigger words, weights and special syntax. Use the supplied details for named characters.
Keep requested visible text verbatim in double quotes, including its language, case, punctuation and line breaks. Describe placement and typography only where relevant."#;

const ANIMA: &str = "Use comma-separated tags first. Combine booru-style tags with descriptive phrases.";
const SD: &str = "Use comma-separated tags and descriptive phrases.";
const TAGS: &str = "Translate descriptions into English tags. Return the finished prompt directly.";
const TAG_GENERATION: &str = r#"Rewrite the idea as a rich image generation tag list. Reword, replace, merge and reorder tags freely for clarity and visual impact. Remove redundancy. Follow the intended meaning, counts, pose, exclusions and art style. Keep proper names, trigger words, weighted syntax and literal artwork text intact.
Imagine a distinctive scene. Select specific visual tags for subject design, gesture, setting, light, color, framing, material, rendering and quality as appropriate. For unnamed original characters, design coordinated hair, eyes, outfit and accessories. For named characters, focus on action, expression and environment instead of guessing their appearance."#;

const TAG_FORMAT: &str = "\nA rich prompt can span 25 to 35 tags and 70 to 100 words, flexible with the idea. Separate short phrases with commas. Preserve supplied weights including parentheses and numerical values. Give the user's choices priority.";
// Coprime lengths vary the pair over 42 rewrites without repeating a fixed example.
const MOODS: &[&str] = &[
    "playful everyday life",
    "bold graphic minimalism",
    "quiet urban solitude",
    "cozy indoor intimacy",
    "dreamlike twilight",
    "energetic street life",
    "windswept open spaces",
];
const DIRECTIONS: &[&str] = &[
    "Refine the existing pose with a small gesture. Show how the subject rests against or relates to nearby surfaces.",
    "Build around a striking color pairing. Echo a distinctive shape or material from the subject in a nearby detail.",
    "Choose an expressive viewpoint and framing. Use foreground overlap, negative space and depth to lead the eye to the subject.",
    "Capture an interaction with one fitting object or surface. Show precise contact, texture and the subject's response.",
    "Choose a particular time and light source. Show the pattern of light and shadow across the subject and setting.",
    "Capture a fleeting change in the surroundings. Show its effect on the subject's silhouette, movement and mood.",
];

const PROSE: &str = "Write natural sentences starting with the subject and action.";
const DESIGN: &str = "Use English sentences even for a non-English request. Keep artwork text and proper names in their original language. Describe the main subject or design in natural sentences. For text layouts, bind each exact string to its location in reading order and allow extra space for required copy.";

pub const ENHANCE_EDIT_PROMPT: &str = r#"Rewrite the user's edit as a concise English instruction. Return only the prompt. Lead with the change and target. Preserve names, trigger words, weights, quality tags, exclusions and explicit constraints. Keep visible text verbatim in double quotes in its original language, including punctuation and line breaks.
Use the picture to identify the edit target. Describe the requested change directly, leaving unrelated details implicit. For a simple edit, one clear instruction is enough. For a complete redraw, describe the requested finished result."#;

impl crate::Model {
    pub(crate) fn apply_image_prompt_style(&self, job: &mut crate::TextJob, mode: EnhanceMode) {
        use crate::Family::*;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let tags = matches!(self.family, Anima | Sdxl | Sd15);
        let creative = tags && mode == EnhanceMode::Generate;
        let system = &mut job.system;
        if creative {
            system.clear();
            system.push_str(TAG_GENERATION);
            job.temperature = 0.78;
            job.repetition_penalty = 1.02;
        }
        system.push_str("\n\n");
        system.push_str(match self.family {
            Anima => ANIMA,
            Sdxl | Sd15 => SD,
            Ideogram46 | QwenImage21 => DESIGN,
            Flux1 | Flux3Klein | MossImage | ZImageTurbo | Krea2 | MiniMaxH3Image => PROSE,
            Wan22 | Ltx25 | MiniMaxH3 => unreachable!("video uses motion prompts"),
        });
        if tags {
            system.push(' ');
            system.push_str(TAGS);
        }
        if creative {
            // Change the focus even when consecutive rewrites use identical input.
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let index = NEXT.fetch_add(1, Ordering::Relaxed);
            system.push('\n');
            system.push_str(DIRECTIONS[index % DIRECTIONS.len()]);
            system.push_str(" If compatible with the subject and no mood was specified, draw inspiration from ");
            system.push_str(MOODS[index % MOODS.len()]);
            system.push('.');
            system.push_str(TAG_FORMAT);
        }
    }
}

pub const ENHANCE_T2V_PROMPT: &str = r#"You turn a user's idea into one detailed video caption for a text-to-video model. The model learned from captions that describe finished clips, so write the caption as a description of the video itself, not as instructions.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded.
- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.
- Describe the scene and action directly. Leave out smells, backstory and intentions.
- Use the supplied facts for dates, prices, names and specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe visible movement of the subject and the environment, and how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Keep one continuous shot unless the user asked for cuts, and keep the subjects and the setting consistent from the first frame to the last.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks.
- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.

Writing
- Use natural English prose.
- Open with the medium and the main subject, then the setting and composition, then the action and camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally.

Return the finished caption directly."#;
pub const ENHANCE_I2V_PROMPT: &str = r#"You turn a user's idea into one detailed motion caption for an image-to-video model. The model animates the image the user supplied, so describe how that image comes to life instead of inventing a new scene.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded.
- The supplied image is the first frame. Describe the subject as it already appears there and keep its identity, clothing, colors, framing and background consistent across the clip.
- Fill in what they left open with concrete choices of movement, camera motion, lighting changes and atmosphere.
- Describe the scene and action directly. Leave out smells, backstory and intentions.
- Use the supplied facts for dates, prices, names and specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe visible movement of the subject and the environment, and how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Keep one continuous shot unless the user asked for cuts, and do not cut to unrelated places or new subjects.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks.
- If the user asks for new visible text without giving it, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.

Writing
- Use natural English prose.
- Open with the main action and the subject as seen in the supplied image, then the setting and composition, then the camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally.

Return the finished caption directly."#;
pub const ENHANCE_REF2V_PROMPT: &str = r#"You turn a user's idea into one detailed video caption for a reference-to-video model. The model receives reference images and generates a new clip that keeps the referenced subjects, so describe the clip and how it uses those references.

Keep the request
- Keep everything the user specified: character name, subjects, counts, actions, relationships, medium, style, mood, colors and anything they excluded.
- Treat the reference images as the source for each subject's identity, appearance, outfit and props. Describe those subjects consistently and never swap or merge their features.
- Name which reference supplies which subject, object or style when the user provided several.
- Fill in what they left open with concrete visual choices: setting, composition and framing, viewpoint, lighting, materials and textures, color palette, and the artistic medium.
- Describe the scene and action directly. Leave out smells, backstory and intentions.
- Use the supplied facts for dates, prices, names and specifications.

Motion
- State the main action first, then how it develops to the end of the clip.
- Describe how the referenced subjects move and behave, then how the camera moves: static, pan, tilt, push in, pull back, orbit or handheld.
- Place the references in a new setting only when the user asked for one; otherwise keep the reference setting.
- Keep one continuous shot unless the user asked for cuts, and keep the subjects consistent from the first frame to the last.
- Fit one action or beat that can finish within the clip, not a sequence of unrelated scenes.

Text in the image
- Quote every piece of visible text exactly, in double quotes. Keep the user's wording, language, spelling, capitalization, punctuation and line breaks.
- If the user asks for a designed image (poster, cover, menu, label, sign, infographic) without giving its text, write short, specific copy that fits instead of placeholders.
- Describe where each text sits and how it looks: position, reading order, alignment, line breaks, relative size, font style, color and spacing.

Writing
- Use natural English prose.
- Open with the medium, the referenced subject and which reference it comes from, then the setting and composition, then the action and camera movement, then lighting, colors and finer details.
- Give positions with words such as left, right, top, bottom, foreground and background, and time with words such as first, then and finally.

Return the finished caption directly."#;
/// 프롬프트 확장이 대상으로 하는 생성 모드.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnhanceMode {
    Generate,
    Edit,
    TextToVideo,
    ImageToVideo,
    ReferenceToVideo,
}
const SINGLE_EDIT: &str = " Refer directly to the target without picture numbers or source labels. Keep the user's target noun and its scope. For example, clothes means the whole outfit. Use specific item names only when requested.";
const MULTI_EDIT: &str = " By default image 1 is the base. Respect the user's source assignments. Use lowercase image numbers only to distinguish sources that matter to this edit. Group details from the same source under one mention. Keep additions distinct from replacements.";
const REGION_EDIT: &str = " The last picture is a close-up of the selected area for context. Apply the change there. This crop has no separate source number.";

impl EnhanceMode {
    pub(crate) fn append_audio_guidance(self, job: &mut crate::TextJob) {
        job.system.push_str(r#"

Sound and speech
- Unless silence is requested, weave specific ambient sound and synchronized effects into the action. Respect exclusions. Do not add music unless requested.
- When speech is requested or clearly implied, identify the speaker, language, delivery and timing. Match visible lips to the line. Preserve supplied dialogue verbatim in double quotes in its original language, even in English prose. If no words are supplied, write one short natural line in the requested language or the user's language. Never invent speech for a quiet scene.
- Keep speech audible over background sound. Spoken words are audio only. Do not add subtitles, captions or on-screen dialogue unless requested."#);
        if self == Self::ReferenceToVideo {
            job.system.push_str(" Preserve the user's exact <Audio N> tags and their assigned voices or sounds. You cannot hear the tracks. Do not invent a transcript or reference numbers.");
        }
        job.prompt.push_str("\n\nInclude scene-appropriate sound unless silence is requested. For speech, have the person performing the speaking action (including a greeting) say the line to the intended listener. Keep their exact words and language, or supply a short line in the user's language if unspecified.");
    }

    pub(crate) fn append_image_guidance(self, job: &mut crate::TextJob) {
        let count = job.images.len();
        if self == Self::Edit {
            job.system.push_str(if count == 1 { SINGLE_EDIT } else { MULTI_EDIT });
            if job.region.is_some() {
                job.system.push_str(REGION_EDIT);
            }
            return;
        }

        let labels = (1..=count)
            .map(|i| format!("image {i}"))
            .collect::<Vec<_>>()
            .join(", ");
        job.system.push_str("\n\nGround the caption in the supplied pictures. Attach each image label directly to the visible subject, feature or frame it supplies. Preserve the user's assignments and numbering. Never render labels as artwork text or give a separate list.");
        if self == Self::ReferenceToVideo {
            let (mut videos, mut stills) = (0, 0);
            let tags = job.images.iter().map(|path| {
                if crate::film::is_video(path) {
                    videos += 1;
                    format!("<Video {videos}>")
                } else {
                    stills += 1;
                    format!("<Picture {stills}>")
                }
            }).collect::<Vec<_>>().join(", ");
            job.prompt.push_str(&format!(
                "\n\nIdentify each subject or style by its exact source tag. The visual inputs in display order correspond to these tags, respectively: {tags}. Video previews show only the first frame."
            ));
            return;
        }
        job.system.push_str(match self {
            Self::ImageToVideo if count == 2 => " Start from the opening frame in image 1 and describe the requested transition to the ending frame in image 2.",
            Self::ImageToVideo => " Describe the motion starting from the first frame in image 1.",
            _ => return,
        });
        // The vision encoder prefixes each attachment with "Picture N". Remind
        // the model of the output spelling after those prefixes and the request.
        job.prompt.push_str(&format!(
            "\n\nIn your opening sentence explicitly name the source of each element using all of these exact lowercase labels: {labels}. Use the pattern 'the [specific visible element] from image 1' for each source, changing the number to match its Picture number. Keep additions distinct from replacements. Use no other image numbers."
        ));
    }

    pub fn system_prompt(self) -> &'static str {
        match self {
            Self::Generate => ENHANCE_SYSTEM_PROMPT,
            Self::Edit => ENHANCE_EDIT_PROMPT,
            Self::TextToVideo => ENHANCE_T2V_PROMPT,
            Self::ImageToVideo => ENHANCE_I2V_PROMPT,
            Self::ReferenceToVideo => ENHANCE_REF2V_PROMPT,
        }
    }
}
