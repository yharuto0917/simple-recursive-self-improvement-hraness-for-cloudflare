import { Agent } from "agents";
import {
  AgentWorkflow,
  type AgentWorkflowEvent,
  type AgentWorkflowStep,
} from "agents/workflows";

export class DomainHarnessAgent extends Agent<Env> {}

export class HarnessWorkflow extends AgentWorkflow<
  DomainHarnessAgent,
  Record<string, never>,
  Record<string, never>,
  Env
> {
  override async run(
    _event: AgentWorkflowEvent<Record<string, never>>,
    _step: AgentWorkflowStep,
  ): Promise<void> {
    return;
  }
}

export default {
  async fetch(): Promise<Response> {
    return new Response(
      JSON.stringify({
        error: {
          code: "NOT_IMPLEMENTED",
          message: "HTTP API is not implemented yet.",
        },
      }),
      {
        status: 501,
        headers: {
          "content-type": "application/json; charset=utf-8",
        },
      },
    );
  },
} satisfies ExportedHandler<Env>;
