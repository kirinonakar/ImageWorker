/// Compatibility entry point for callers without a model. Keep their wording
/// intact instead of injecting an unrelated fixed style.
pub fn enhance_prompt(prompt: &str) -> String {
    prompt.trim().to_owned()
}

pub const ENHANCE_SYSTEM_PROMPT: &str = r#"Write the finished image prompt in English. Return the prompt directly. Preserve the user's subject, count, action, relationships, exclusions, requested style and framing. Rephrase and organize the idea freely. Keep names, trigger words, explicit weights and literal artwork text intact, including original script and line breaks.
Build one coherent image. Develop sparse ideas with specific details that belong together. Choose the level of detail to suit the brief. Convey mood through visible choices. Use precise material and color terms tied to objects. Give each detail a reason to belong to this subject. Favor concrete nouns and active verbs over generic intensifiers, stock mood words and quality filler. Respect the original palette and requested style."#;

pub const ENHANCE_EDIT_PROMPT: &str = r#"Write one plain English paragraph ready for the image editor. Ground the change in the pictures. Match the operation exactly: changing an attribute keeps the same objects, while a replacement changes the object. A category covers its matching parts; a specific target stays local. Apply a requested color to every targeted part, preserving variations from existing light and texture. Retain supplied names, weights and literal artwork text in its original language.
Describe the target, resulting appearance and its integration with the existing image. Make preservation specific to the edit, grouping unchanged content by role. For a redesign develop the new composition around the retained features. Return just the edit prompt, without headings or commentary."#;

const ANIMA: &str = "Use a sequence of lowercase, comma-separated anime illustration tags with spaces inside tags. Order applicable tags by quality and metadata, subject counts, character and series, artist if supplied, then visual attributes. Use the user's quality and style cues. Follow the tags with a natural English caption for interactions or spatial relationships that tags alone cannot express. Proper names retain their spelling.";
const SD: &str = "Use comma-separated tags and short visual phrases. Put the defining subject and requested changes early. Preserve trigger words, parentheses and numerical weights.";
const TAG_DETAIL: &str = "For an original subject, develop a distinctive visual design in the requested framing. Choose a specific gesture or interaction and details of form, clothing or materials that support it. Use setting, light and rendering to connect those details. A rich prompt can span 70 to 100 words. For a named character leave unspecified identity traits to the model.";
const MOSS: &str = "Write one cohesive caption in a single paragraph, giving each piece of information once. Establish the medium, subject and action, then connect placement, viewpoint, materials and light. For designed images, describe groups, relative prominence and reading order in spatial language. Quote each visible string at its position.";
const QWEN: &str = "Write a detailed paragraph as an observer of the finished image. Express counts in natural English, for example 1girl becomes one girl. Anchor the subject and action, then develop the setting, spatial relationships, surfaces and light. Integrate quoted lettering in reading order with position, scale and typography. Apply production instructions silently.";
const H3: &str = "Describe the complete finished image in one paragraph. Open with the kind of image and its purpose. Establish layout, subject count, placement, viewpoint and empty space before individual actions, materials and style. Bind each quoted string to its intended place and appearance.";
const PROSE: &str = "Use natural sentences. Lead with the subject and action, then describe spatial relationships, setting, materials and light as a unified image.";
const DESIGN: &str = "Describe the main visual and composition in natural sentences. Bind each quoted string to its location, typography, hierarchy and reading order.";

const CANVAS: &str = "The supplied picture is the starting canvas. Write an English prompt depicting the requested result. Focus on the modified content. First identify which objects are targeted. For a group such as clothing, apply the change to every garment, including inner layers. Give each target its new appearance, material, placement and lighting. Describe only the finished state using the source style and composition. Preserve supplied names, weights and literal text.";
const ANIMA_CANVAS: &str = "For an anime illustration describe the character, pose and visible relationships in natural sentences.";
const MOSS_CANVAS: &str = "Write a cohesive caption centered on the new appearance. Use spatial relationships to connect the affected parts. For a design keep each quoted string in its intended location.";
const QWEN_EDIT: &str = "Lead with an actionable change. For a local edit, identify the affected parts, describe the new visual properties and their boundaries, then specify the important invariants in one related clause. For a scene built from references, develop the full target composition and state each source's role.";
const H3_EDIT: &str = "Write one connected paragraph. Identify the relevant source subject, describe its place and relationships in the finished composition, then develop the new appearance and how it blends with the original. Use stable subject descriptions through the paragraph.";
const REGION_EDIT: &str = "The last picture is a close-up of the selected area, part of the base canvas. Apply the edit there. Treat the crop as context, not another source.";

impl crate::Model {
    pub(crate) fn configure_image_prompt(&self, job: &mut crate::TextJob) {
        use crate::Family::*;
        let editing = !job.images.is_empty();
        let reference_edit = editing && self.reference();
        let system = &mut job.system;
        if editing && !reference_edit {
            // Img2img consumes a target caption, not a reference-edit instruction.
            system.clear();
            system.push_str(CANVAS);
        }
        let mut add = |rule: &str| {
            system.push('\n');
            system.push_str(rule);
        };
        if reference_edit {
            match self.family {
                QwenImage21 => add(QWEN_EDIT),
                MiniMaxH3Image => {
                    if job.images.len() == 1 {
                        add(&format!("{H3_EDIT} Describe changed attributes in their final state, leaving their original values implicit."));
                    } else {
                        add(H3_EDIT);
                    }
                }
                _ => add("State the operation and its target first. Keep object replacement distinct from adding a new object."),
            }
            if job.images.len() == 1 {
                add("Refer directly to the target in ordinary language without numbering the picture.");
                if job.region.is_none() {
                    job.prompt.push_str("\n\nResolve the target before writing. If the request names a group, identify all its members in the picture and assign the requested property to each one, including layered or partly visible items. State each affected item's final appearance clearly. Leave unrelated parts implicit.");
                }
            } else {
                let sources = (1..=job.images.len()).map(|i| match self.family {
                    QwenImage21 => format!("<image{i}>"),
                    MiniMaxH3Image => format!("<Picture {i}>"),
                    _ => format!("image {i}"),
                }).collect::<Vec<_>>().join(", ");
                add("Identify the base and borrowed content in the opening clause. Respect the user's assignments. Introduce each source once, then use ordinary nouns for those subjects.");
                // The vision encoder labels inputs as Picture N. Remind the
                // rewriter of the target model's spelling after the user text.
                job.prompt.push_str(&format!("\n\nSource labels in input order: {sources}. Use each relevant label exactly as printed, including angle brackets where present. Return just the finished paragraph."));
            }
        } else {
            add(match self.family {
                Anima if editing => ANIMA_CANVAS,
                Anima => ANIMA,
                Sdxl | Sd15 => SD,
                MossImage if editing => MOSS_CANVAS,
                MossImage => MOSS,
                QwenImage21 => QWEN,
                MiniMaxH3Image => H3,
                Ideogram46 => DESIGN,
                Flux1 | Flux3Klein | ZImageTurbo | Krea2 => PROSE,
                Wan22 | Ltx25 | MiniMaxH3 => unreachable!("video uses motion prompts"),
            });
            if editing {
                job.prompt.push_str("\n\nDescribe the changed parts as they now appear together. Start with their new appearance.");
            } else if matches!(self.family, Anima | Sdxl | Sd15) {
                add(TAG_DETAIL);
            }
        }
        if job.region.is_some() {
            add(REGION_EDIT);
        }
        // Give generation room to vary while keeping edits close to the input.
        job.temperature = if editing { 0.35 } else { 0.7 };
        job.repetition_penalty = 1.02;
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

    pub(crate) fn append_video_guidance(self, job: &mut crate::TextJob) {
        let count = job.images.len();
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
