package tui

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	"github.com/yharuto0917/simple-recursive-self-improvement-hraness-for-cloudflare/cli/internal/api"
)

func typeText(t *testing.T, m Model, s string) Model {
	t.Helper()
	for _, r := range s {
		m, _ = updateModel(t, m, keyChar(r))
	}
	return m
}

func clearField(t *testing.T, m Model, count int) Model {
	t.Helper()
	for range count {
		m, _ = updateModel(t, m, keySpecial(tea.KeyBackspace))
	}
	return m
}

func seededConfigModel(t *testing.T, client *mockClient, cfg api.DomainConfigResponse) Model {
	t.Helper()
	m := NewModel(client, Options{Domain: "demo"})
	m.now = fixedClock()
	m.toastDuration = time.Millisecond
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 120, Height: 40})
	m, _ = updateModel(t, m, configLoadedMsg{
		seq:      m.configSeq,
		resp:     cfg,
		loadedAt: fixedClock()(),
	})
	return m
}

func TestConfigModalOpenEditSaveAndHeaderUpdate(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Overrides: api.RunConfigOverrides{},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
	}

	client := &mockClient{
		patchConfigFn: func(_ context.Context, domain string, req api.ConfigPatchRequest) (api.DomainConfigResponse, error) {
			eff := initialCfg.Defaults
			var ov api.RunConfigOverrides
			if req.SolverModel.Present && req.SolverModel.Value != nil {
				v := *req.SolverModel.Value
				eff.SolverModel = v
				ov.SolverModel = &v
			}
			if req.ImproverModel.Present && req.ImproverModel.Value != nil {
				v := *req.ImproverModel.Value
				eff.ImproverModel = v
				ov.ImproverModel = &v
			}
			if req.MaxToolTurns.Present && req.MaxToolTurns.Value != nil {
				v := *req.MaxToolTurns.Value
				eff.MaxToolTurns = v
				ov.MaxToolTurns = &v
			}
			return api.DomainConfigResponse{
				Domain:    domain,
				Defaults:  initialCfg.Defaults,
				Overrides: ov,
				Effective: eff,
			}, nil
		},
	}

	m := seededConfigModel(t, client, initialCfg)

	// Open modal via 'm'
	m, _ = updateModel(t, m, keyChar('m'))
	if !m.configModal.IsOpen() {
		t.Fatalf("expected config modal to open on 'm'")
	}
	modalView := stripANSI(m.View().Content)
	for _, want := range []string{"Solver Model", "Improver Model", "Max Tool Turns", "default: gemini-2.5-flash", "default: gemini-2.5-pro"} {
		if !strings.Contains(modalView, want) {
			t.Errorf("open modal view missing %q:\n%s", want, modalView)
		}
	}

	// Type Solver Model, Tab -> Improver Model, Tab -> Max Tool Turns, Enter -> save
	m = typeText(t, m, "gemini-2.5-pro")
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m = typeText(t, m, "gemini-2.5-flash")
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m = typeText(t, m, "18")

	m, submitCmd := updateModel(t, m, keySpecial(tea.KeyEnter))
	if submitCmd == nil {
		t.Fatalf("expected PatchConfig cmd on Enter, validationErr=%q", m.configModal.ValidationError())
	}
	for _, msg := range collectCmdMsgs(submitCmd) {
		m, _ = updateModel(t, m, msg)
	}

	if client.patchConfigCalls != 1 {
		t.Fatalf("expected 1 PatchConfig call, got %d", client.patchConfigCalls)
	}
	gotReq := client.patchReqs[0]
	if !gotReq.SolverModel.Present || gotReq.SolverModel.Value == nil || *gotReq.SolverModel.Value != "gemini-2.5-pro" {
		t.Errorf("unexpected SolverModel patch: %+v", gotReq.SolverModel)
	}
	if !gotReq.ImproverModel.Present || gotReq.ImproverModel.Value == nil || *gotReq.ImproverModel.Value != "gemini-2.5-flash" {
		t.Errorf("unexpected ImproverModel patch: %+v", gotReq.ImproverModel)
	}
	if !gotReq.MaxToolTurns.Present || gotReq.MaxToolTurns.Value == nil || *gotReq.MaxToolTurns.Value != 18 {
		t.Errorf("unexpected MaxToolTurns patch: %+v", gotReq.MaxToolTurns)
	}

	if m.configModal.IsOpen() {
		t.Fatalf("expected modal to close after successful PatchConfig")
	}
	afterView := stripANSI(m.View().Content)
	for _, want := range []string{"S:gemini-2.5-pro", "I:gemini-2.5-flash", "T:18", "Config updated:"} {
		if !strings.Contains(afterView, want) {
			t.Errorf("dashboard after config save missing %q:\n%s", want, afterView)
		}
	}
}

func TestConfigModalWidthPersistsAcrossUpdateAnd40x14Clamp(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
	}

	m := seededConfigModel(t, &mockClient{}, initialCfg)
	wideInputW := m.configModal.InputWidth()

	// Resize to 50x20 -> Update() persists smaller input width
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 50, Height: 20})
	narrowInputW := m.configModal.InputWidth()
	if narrowInputW >= wideInputW {
		t.Fatalf("expected ConfigModal input width to shrink on resize 120x40 -> 50x20 (wide=%d, narrow=%d)", wideInputW, narrowInputW)
	}
	m, _ = updateModel(t, m, keyChar('m'))
	_ = m.View()
	if m.configModal.InputWidth() != narrowInputW {
		t.Fatalf("expected ConfigModal input width to persist across View() calls, got %d vs %d", m.configModal.InputWidth(), narrowInputW)
	}

	// Narrowest supported 40x14 terminal: modal must fit strictly inside 40 cols and 14 rows.
	m, _ = updateModel(t, m, tea.WindowSizeMsg{Width: 40, Height: 14})
	content := m.View().Content
	lines := strings.Split(content, "\n")
	if len(lines) != 14 {
		t.Fatalf("expected 40x14 config modal height == 14, got %d:\n%s", len(lines), stripANSI(content))
	}
	for i, line := range lines {
		if lw := lipgloss.Width(line); lw > 40 {
			t.Errorf("40x14 config modal line %d exceeds 40 cols (got %d): %q", i, lw, stripANSI(line))
		}
	}
}

func TestConfigModalBlankFieldSendsExplicitNullReset(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Overrides: api.RunConfigOverrides{
			SolverModel:   strPtr("gemini-2.5-pro"),
			ImproverModel: strPtr("gemini-2.5-pro"),
			MaxToolTurns:  intPtr(20),
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-pro",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  20,
		},
	}

	client := &mockClient{}
	m := seededConfigModel(t, client, initialCfg)

	// Open modal (pre-filled with current overrides), clear Solver Model and Max Tool Turns
	m, _ = updateModel(t, m, keyChar('m'))
	m = clearField(t, m, len("gemini-2.5-pro"))
	// Tab past Improver Model (keep it set) to Max Tool Turns and clear it
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m = clearField(t, m, len("20"))

	m, submitCmd := updateModel(t, m, keySpecial(tea.KeyEnter))
	if submitCmd == nil {
		t.Fatalf("expected PatchConfig cmd on Enter")
	}
	for _, msg := range collectCmdMsgs(submitCmd) {
		m, _ = updateModel(t, m, msg)
	}

	if client.patchConfigCalls != 1 {
		t.Fatalf("expected 1 PatchConfig call, got %d", client.patchConfigCalls)
	}
	rawJSON, err := json.Marshal(client.patchReqs[0])
	if err != nil {
		t.Fatalf("marshal patch req: %v", err)
	}
	wantJSON := `{"solverModel":null,"improverModel":"gemini-2.5-pro","maxToolTurns":null}`
	if string(rawJSON) != wantJSON {
		t.Fatalf("expected explicit null reset JSON %s, got %s", wantJSON, string(rawJSON))
	}
}

func TestConfigModalCtrlRFullReset(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Overrides: api.RunConfigOverrides{
			SolverModel:  strPtr("gemini-2.5-pro"),
			MaxToolTurns: intPtr(25),
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-pro",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  25,
		},
	}

	client := &mockClient{
		patchConfigFn: func(_ context.Context, domain string, _ api.ConfigPatchRequest) (api.DomainConfigResponse, error) {
			return api.DomainConfigResponse{
				Domain:    domain,
				Defaults:  initialCfg.Defaults,
				Effective: initialCfg.Defaults,
			}, nil
		},
	}
	m := seededConfigModel(t, client, initialCfg)

	m, _ = updateModel(t, m, keyChar('m'))
	m, resetCmd := updateModel(t, m, keyCtrl('r'))
	if resetCmd == nil {
		t.Fatalf("expected PatchConfig cmd on Ctrl+R")
	}
	for _, msg := range collectCmdMsgs(resetCmd) {
		m, _ = updateModel(t, m, msg)
	}

	if client.patchConfigCalls != 1 {
		t.Fatalf("expected 1 PatchConfig call on Ctrl+R, got %d", client.patchConfigCalls)
	}
	rawJSON, err := json.Marshal(client.patchReqs[0])
	if err != nil {
		t.Fatalf("marshal ctrl+r patch: %v", err)
	}
	wantJSON := `{"solverModel":null,"improverModel":null,"maxToolTurns":null}`
	if string(rawJSON) != wantJSON {
		t.Fatalf("expected all-null JSON %s, got %s", wantJSON, string(rawJSON))
	}
	if m.configModal.IsOpen() {
		t.Fatalf("expected modal closed after Ctrl+R reset succeeds")
	}
}

func TestConfigModalClientSideValidationErrors(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
	}

	// Case 1: maxToolTurns out of range (31)
	client := &mockClient{}
	m := seededConfigModel(t, client, initialCfg)
	m, _ = updateModel(t, m, keyChar('m'))
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m, _ = updateModel(t, m, keySpecial(tea.KeyTab))
	m = typeText(t, m, "31")
	m, cmd := updateModel(t, m, keySpecial(tea.KeyEnter))
	if cmd != nil || client.patchConfigCalls != 0 {
		t.Fatalf("expected validation rejection for maxToolTurns=31, got cmd=%v calls=%d", cmd != nil, client.patchConfigCalls)
	}
	if !m.configModal.IsOpen() || !strings.Contains(m.View().Content, "between 1 and 30") {
		t.Errorf("expected out-of-range error in modal view:\n%s", m.View().Content)
	}

	// Case 2: maxToolTurns non-integer ("abc")
	m = clearField(t, m, 2)
	m = typeText(t, m, "abc")
	m, cmd = updateModel(t, m, keySpecial(tea.KeyEnter))
	if cmd != nil || client.patchConfigCalls != 0 {
		t.Fatalf("expected validation rejection for non-integer maxToolTurns")
	}
	if !strings.Contains(m.View().Content, "integer between 1 and 30") {
		t.Errorf("expected non-integer error in modal view:\n%s", m.View().Content)
	}

	// Case 3: invalid model name ("BAD_MODEL!") via Shift+Tab back to Solver Model
	m = clearField(t, m, 3)
	m, _ = updateModel(t, m, tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift})
	m, _ = updateModel(t, m, tea.KeyPressMsg{Code: tea.KeyTab, Mod: tea.ModShift})
	m = typeText(t, m, "BAD_MODEL!")
	m, cmd = updateModel(t, m, keySpecial(tea.KeyEnter))
	if cmd != nil || client.patchConfigCalls != 0 {
		t.Fatalf("expected validation rejection for invalid model name")
	}
	if !strings.Contains(m.View().Content, "invalid model name") {
		t.Errorf("expected invalid model name error in modal view:\n%s", m.View().Content)
	}
}

func TestConfigModalEscCancelSeqRaceAndServerErrorBlinkResume(t *testing.T) {
	initialCfg := api.DomainConfigResponse{
		Domain: "demo",
		Defaults: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
		Effective: api.RunConfig{
			SolverModel:   "gemini-2.5-flash",
			ImproverModel: "gemini-2.5-pro",
			MaxToolTurns:  12,
		},
	}

	client := &mockClient{
		patchConfigFn: func(_ context.Context, _ string, _ api.ConfigPatchRequest) (api.DomainConfigResponse, error) {
			return api.DomainConfigResponse{}, &api.APIError{StatusCode: 400, Code: api.ErrCodeInvalidRequest, Message: "rejected by server"}
		},
	}
	m := seededConfigModel(t, client, initialCfg)

	// 1. Esc cancels without calling PatchConfig
	m, _ = updateModel(t, m, keyChar('m'))
	m = typeText(t, m, "gemini-2.5-pro")
	m, cmd := updateModel(t, m, keySpecial(tea.KeyEsc))
	if cmd != nil || client.patchConfigCalls != 0 {
		t.Fatalf("expected Esc to cancel without calling PatchConfig")
	}
	if m.configModal.IsOpen() {
		t.Fatalf("expected modal closed after Esc")
	}

	// 2. Seq race guard: submit -> Esc while in-flight -> delayed configPatchedMsg is DROPPED!
	m, _ = updateModel(t, m, keyChar('m'))
	m = typeText(t, m, "gemini-2.5-pro")
	m, _ = updateModel(t, m, keySpecial(tea.KeyEnter))
	stalePatchSeq := m.configPatchSeq
	m, _ = updateModel(t, m, keySpecial(tea.KeyEsc)) // increments configPatchSeq
	m, _ = updateModel(t, m, configPatchedMsg{
		seq: stalePatchSeq,
		resp: api.DomainConfigResponse{
			Domain: "demo",
			Effective: api.RunConfig{
				SolverModel:   "stale-should-be-dropped",
				ImproverModel: "gemini-2.5-pro",
				MaxToolTurns:  12,
			},
		},
	})
	if m.config.Effective.SolverModel == "stale-should-be-dropped" || m.toastMsg != "" {
		t.Fatalf("expected stale patch response after Esc to be dropped, got model=%q toast=%q", m.config.Effective.SolverModel, m.toastMsg)
	}

	// 3. Server error keeps modal open, displays error, AND returns focus/blink cmd to resume cursor blinking.
	m, _ = updateModel(t, m, keyChar('m'))
	m = typeText(t, m, "gemini-2.5-pro")
	m, submitCmd := updateModel(t, m, keySpecial(tea.KeyEnter))
	var errFollowUp tea.Cmd
	for _, msg := range collectCmdMsgs(submitCmd) {
		m, errFollowUp = updateModel(t, m, msg)
	}
	if !m.configModal.IsOpen() {
		t.Fatalf("expected modal to remain open on server PatchConfig error")
	}
	if !strings.Contains(m.View().Content, "rejected by server") {
		t.Errorf("expected server error displayed inside modal:\n%s", m.View().Content)
	}
	if errFollowUp == nil {
		t.Errorf("expected non-nil focus/blink tea.Cmd returned after server error to resume cursor blinking")
	}
}
