#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum ViewportMode {
    #[default]
    Render,
    GlassBox3D,
    Overlay,
}

impl ViewportMode {
    pub(crate) const ALL: [Self; 3] = [Self::Render, Self::GlassBox3D, Self::Overlay];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Render => "Render",
            Self::GlassBox3D => "3D Glass-Box",
            Self::Overlay => "Overlay",
        }
    }

    pub(crate) const fn placeholder(self) -> &'static str {
        match self {
            Self::Render => "CPU render preview",
            Self::GlassBox3D => "Scene and path visualization",
            Self::Overlay => "Render and path overlay",
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum InspectorTab {
    #[default]
    Material,
    Diagnostics,
    PathInspector,
}

impl InspectorTab {
    pub(crate) const ALL: [Self; 3] = [Self::Material, Self::Diagnostics, Self::PathInspector];

    pub(crate) const fn label(self) -> &'static str {
        match self {
            Self::Material => "Material",
            Self::Diagnostics => "Diagnostics",
            Self::PathInspector => "Path Inspector",
        }
    }

    pub(crate) const fn placeholder(self) -> &'static str {
        match self {
            Self::Material => "OpenPBR material controls will appear here.",
            Self::Diagnostics => "Lobe plots and White Furnace results will appear here.",
            Self::PathInspector => "Recorded pixel paths will appear here.",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Message {
    ViewportSelected(ViewportMode),
    SplitViewToggled(bool),
    InspectorTabSelected(InspectorTab),
}

#[derive(Debug, Default)]
pub(crate) struct AppState {
    pub(crate) viewport_mode: ViewportMode,
    pub(crate) split_view: bool,
    pub(crate) inspector_tab: InspectorTab,
}

impl AppState {
    pub(crate) fn update(&mut self, message: Message) {
        match message {
            Message::ViewportSelected(mode) => {
                self.viewport_mode = mode;
                self.split_view = false;
            }
            Message::SplitViewToggled(split) => self.split_view = split,
            Message::InspectorTabSelected(tab) => self.inspector_tab = tab,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_switches_and_split_preserves_the_selected_mode() {
        let mut state = AppState::default();
        assert_eq!(state.viewport_mode, ViewportMode::Render);
        assert!(!state.split_view);
        for mode in [
            ViewportMode::GlassBox3D,
            ViewportMode::Overlay,
            ViewportMode::Render,
        ] {
            state.update(Message::ViewportSelected(mode));
            assert_eq!(state.viewport_mode, mode);
            state.update(Message::SplitViewToggled(true));
            assert!(state.split_view);
            state.update(Message::SplitViewToggled(false));
            assert!(!state.split_view);
            assert_eq!(state.viewport_mode, mode);
        }
        state.update(Message::SplitViewToggled(true));
        state.update(Message::ViewportSelected(ViewportMode::Overlay));
        assert!(!state.split_view);
        assert_eq!(state.viewport_mode, ViewportMode::Overlay);
    }

    #[test]
    fn inspector_tabs_switch_independently_of_the_viewport() {
        let mut state = AppState::default();
        assert_eq!(state.inspector_tab, InspectorTab::Material);
        state.update(Message::SplitViewToggled(true));
        for tab in InspectorTab::ALL {
            state.update(Message::InspectorTabSelected(tab));
            assert_eq!(state.inspector_tab, tab);
            assert!(state.split_view);
        }
    }
}
