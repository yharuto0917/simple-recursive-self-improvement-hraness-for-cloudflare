package tui

import (
	"fmt"
	"strconv"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/render"
)

const (
	configFieldSolver = iota
	configFieldImprover
	configFieldMaxTurns
	configFieldCount
)

// ConfigModalAction reports the outcome of a key/message handled by ConfigModal.
type ConfigModalAction int

const (
	ConfigModalNone ConfigModalAction = iota
	ConfigModalCancel
	ConfigModalSubmit
)

// ConfigModal implements the centered `m`-key modal for editing domain model & turn overrides.
type ConfigModal struct {
	open          bool
	inputs        [configFieldCount]textinput.Model
	focused       int
	defaults      api.RunConfig
	overrides     api.RunConfigOverrides
	validationErr string
	submitting    bool
	theme         render.Theme
}

// NewConfigModal creates a closed ConfigModal with 3 textinput fields.
func NewConfigModal(theme render.Theme) ConfigModal {
	var m ConfigModal
	m.theme = theme
	styles := textinput.DefaultStyles(theme.IsDark)
	for i := range m.inputs {
		ti := textinput.New()
		ti.Prompt = ""
		ti.CharLimit = 128
		ti.SetWidth(40)
		ti.SetStyles(styles)
		m.inputs[i] = ti
	}
	m.inputs[configFieldMaxTurns].CharLimit = 8
	return m
}

// IsOpen reports whether the modal is currently visible.
func (m *ConfigModal) IsOpen() bool {
	return m.open
}

// SetTheme updates visual styles for the modal and its inputs.
func (m *ConfigModal) SetTheme(theme render.Theme) {
	m.theme = theme
	styles := textinput.DefaultStyles(theme.IsDark)
	for i := range m.inputs {
		m.inputs[i].SetStyles(styles)
	}
}

// Open opens the modal pre-populated with current overrides and default placeholders.
func (m *ConfigModal) Open(cfg api.DomainConfigResponse, hasConfig bool) tea.Cmd {
	m.open = true
	m.focused = configFieldSolver
	m.validationErr = ""
	m.submitting = false
	m.defaults = cfg.Defaults
	m.overrides = cfg.Overrides

	if hasConfig && cfg.Defaults.SolverModel != "" {
		m.inputs[configFieldSolver].Placeholder = fmt.Sprintf("default: %s", cfg.Defaults.SolverModel)
	} else {
		m.inputs[configFieldSolver].Placeholder = "default solver model (blank resets)"
	}

	if hasConfig && cfg.Defaults.ImproverModel != "" {
		m.inputs[configFieldImprover].Placeholder = fmt.Sprintf("default: %s", cfg.Defaults.ImproverModel)
	} else {
		m.inputs[configFieldImprover].Placeholder = "default improver model (blank resets)"
	}

	if hasConfig && cfg.Defaults.MaxToolTurns > 0 {
		m.inputs[configFieldMaxTurns].Placeholder = fmt.Sprintf("default: %d (1..30)", cfg.Defaults.MaxToolTurns)
	} else {
		m.inputs[configFieldMaxTurns].Placeholder = "1..30 (blank resets)"
	}

	if cfg.Overrides.SolverModel != nil {
		m.inputs[configFieldSolver].SetValue(*cfg.Overrides.SolverModel)
	} else {
		m.inputs[configFieldSolver].SetValue("")
	}

	if cfg.Overrides.ImproverModel != nil {
		m.inputs[configFieldImprover].SetValue(*cfg.Overrides.ImproverModel)
	} else {
		m.inputs[configFieldImprover].SetValue("")
	}

	if cfg.Overrides.MaxToolTurns != nil {
		m.inputs[configFieldMaxTurns].SetValue(strconv.Itoa(*cfg.Overrides.MaxToolTurns))
	} else {
		m.inputs[configFieldMaxTurns].SetValue("")
	}

	for i := range m.inputs {
		m.inputs[i].CursorEnd()
		if i == m.focused {
			continue
		}
		m.inputs[i].Blur()
	}
	return m.inputs[m.focused].Focus()
}

// Close closes the modal and resets submission state.
func (m *ConfigModal) Close() {
	m.open = false
	m.submitting = false
	m.validationErr = ""
	for i := range m.inputs {
		m.inputs[i].Blur()
	}
}

// SetError displays a server-side save failure inside the modal and re-enables editing.
func (m *ConfigModal) SetError(msg string) {
	m.submitting = false
	m.validationErr = msg
}

// ValidationError returns the current validation or save error text shown in the modal.
func (m *ConfigModal) ValidationError() string {
	return m.validationErr
}

// Update processes keyboard and input messages while the modal is open.
func (m *ConfigModal) Update(msg tea.Msg) (ConfigModalAction, api.ConfigPatchRequest, tea.Cmd) {
	if !m.open {
		return ConfigModalNone, api.ConfigPatchRequest{}, nil
	}

	if keyMsg, ok := msg.(tea.KeyPressMsg); ok {
		switch keyMsg.String() {
		case "esc":
			m.Close()
			return ConfigModalCancel, api.ConfigPatchRequest{}, nil

		case "tab", "down":
			if m.submitting {
				return ConfigModalNone, api.ConfigPatchRequest{}, nil
			}
			return ConfigModalNone, api.ConfigPatchRequest{}, m.moveFocus(1)

		case "shift+tab", "up":
			if m.submitting {
				return ConfigModalNone, api.ConfigPatchRequest{}, nil
			}
			return ConfigModalNone, api.ConfigPatchRequest{}, m.moveFocus(-1)

		case "ctrl+r":
			if m.submitting {
				return ConfigModalNone, api.ConfigPatchRequest{}, nil
			}
			m.validationErr = ""
			m.submitting = true
			req := api.ConfigPatchRequest{
				SolverModel:   api.Null[string](),
				ImproverModel: api.Null[string](),
				MaxToolTurns:  api.Null[int](),
			}
			return ConfigModalSubmit, req, nil

		case "enter":
			if m.submitting {
				return ConfigModalNone, api.ConfigPatchRequest{}, nil
			}
			req, err := m.buildAndValidatePatch()
			if err != nil {
				m.validationErr = err.Error()
				return ConfigModalNone, api.ConfigPatchRequest{}, nil
			}
			m.validationErr = ""
			m.submitting = true
			return ConfigModalSubmit, req, nil
		}
	}

	if m.submitting {
		return ConfigModalNone, api.ConfigPatchRequest{}, nil
	}

	prevVal := m.inputs[m.focused].Value()
	var cmd tea.Cmd
	m.inputs[m.focused], cmd = m.inputs[m.focused].Update(msg)
	if m.inputs[m.focused].Value() != prevVal {
		m.validationErr = ""
	}
	return ConfigModalNone, api.ConfigPatchRequest{}, cmd
}

func (m *ConfigModal) moveFocus(delta int) tea.Cmd {
	m.inputs[m.focused].Blur()
	m.focused = (m.focused + delta + configFieldCount) % configFieldCount
	return m.inputs[m.focused].Focus()
}

func (m *ConfigModal) buildAndValidatePatch() (api.ConfigPatchRequest, error) {
	var req api.ConfigPatchRequest

	solverRaw := strings.TrimSpace(m.inputs[configFieldSolver].Value())
	if solverRaw == "" {
		req.SolverModel = api.Null[string]()
	} else {
		if err := api.ValidateModelName(solverRaw); err != nil {
			return api.ConfigPatchRequest{}, fmt.Errorf("Solver Model: %w", err)
		}
		req.SolverModel = api.Some(solverRaw)
	}

	improverRaw := strings.TrimSpace(m.inputs[configFieldImprover].Value())
	if improverRaw == "" {
		req.ImproverModel = api.Null[string]()
	} else {
		if err := api.ValidateModelName(improverRaw); err != nil {
			return api.ConfigPatchRequest{}, fmt.Errorf("Improver Model: %w", err)
		}
		req.ImproverModel = api.Some(improverRaw)
	}

	turnsRaw := strings.TrimSpace(m.inputs[configFieldMaxTurns].Value())
	if turnsRaw == "" {
		req.MaxToolTurns = api.Null[int]()
	} else {
		turns, err := strconv.Atoi(turnsRaw)
		if err != nil {
			return api.ConfigPatchRequest{}, fmt.Errorf(
				"Max Tool Turns: must be an integer between %d and %d",
				api.MinToolTurns,
				api.MaxToolTurns,
			)
		}
		if err := api.ValidateMaxToolTurns(turns); err != nil {
			return api.ConfigPatchRequest{}, fmt.Errorf("Max Tool Turns: %w", err)
		}
		req.MaxToolTurns = api.Some(turns)
	}

	if err := api.ValidateConfigPatchRequest(req); err != nil {
		return api.ConfigPatchRequest{}, err
	}
	return req, nil
}

// View renders the centered config modal box for the given terminal dimensions.
func (m *ConfigModal) View(width, height int) string {
	if width <= 0 {
		width = DefaultWidth
	}
	if height <= 0 {
		height = DefaultHeight
	}

	boxWidth := minInt(66, maxInt(44, width-8))
	inputWidth := maxInt(20, boxWidth-10)
	for i := range m.inputs {
		m.inputs[i].SetWidth(inputWidth)
	}

	labels := [configFieldCount]string{
		"Solver Model",
		"Improver Model",
		fmt.Sprintf("Max Tool Turns (%d-%d)", api.MinToolTurns, api.MaxToolTurns),
	}

	var lines []string
	lines = append(lines, m.theme.ModalTitle.Render("Domain Model & Turn Overrides"))
	lines = append(lines, m.theme.Muted.Render("Leave a field blank and press Enter to reset it to the default (null)."))
	lines = append(lines, "")

	for i := range m.inputs {
		marker := "  "
		labelStyle := m.theme.ModalLabel
		if i == m.focused {
			marker = m.theme.Accent.Render("▸ ")
			labelStyle = m.theme.Accent
		}
		lines = append(lines, marker+labelStyle.Render(labels[i]))
		lines = append(lines, "  "+m.inputs[i].View())
		lines = append(lines, "")
	}

	switch {
	case m.validationErr != "":
		lines = append(lines, m.theme.Error.Render("Error: "+m.validationErr))
		lines = append(lines, "")
	case m.submitting:
		lines = append(lines, m.theme.Info.Render("Saving overrides..."))
		lines = append(lines, "")
	}

	lines = append(lines, m.theme.Muted.Render("Tab/Shift+Tab: Move  Enter: Save  Ctrl+R: Reset All  Esc: Cancel"))

	box := m.theme.ModalBox.Width(boxWidth).Render(strings.Join(lines, "\n"))
	return lipgloss.Place(width, height, lipgloss.Center, lipgloss.Center, box)
}
