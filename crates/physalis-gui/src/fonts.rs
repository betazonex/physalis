use iced::{Font, font::Weight};

pub(crate) const UI: Font = Font::with_name("IBM Plex Sans");
pub(crate) const UI_MEDIUM: Font = Font {
    weight: Weight::Medium,
    ..UI
};
pub(crate) const MONO: Font = Font::with_name("IBM Plex Mono");

pub(crate) const FACES: [&[u8]; 3] = [
    include_bytes!("../assets/fonts/IBMPlexSans-Regular.ttf"),
    include_bytes!("../assets/fonts/IBMPlexSans-Medium.ttf"),
    include_bytes!("../assets/fonts/IBMPlexMono-Regular.ttf"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_fonts_register_with_the_requested_families_and_weights() {
        use iced::advanced::graphics::text::font_system;
        use std::borrow::Cow;

        let mut fonts = font_system().write().unwrap();
        for (bytes, family, weight, monospace) in [
            (FACES[0], "IBM Plex Sans", 400, false),
            (FACES[1], "IBM Plex Sans", 500, false),
            (FACES[2], "IBM Plex Mono", 400, true),
        ] {
            assert!(bytes.len() > 12);
            let previous_faces = fonts.raw().db().faces().count();
            fonts.load_font(Cow::Borrowed(bytes));
            let db = fonts.raw().db();
            assert_eq!(db.faces().count(), previous_faces + 1);
            assert!(
                db.faces().any(|face| {
                    face.families.iter().any(|(name, _)| name == family)
                        && face.weight.0 == weight
                        && face.monospaced == monospace
                }),
                "{family} {weight}"
            );
        }
    }
}
