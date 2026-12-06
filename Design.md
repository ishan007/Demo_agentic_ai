## Design note
### 1. Why an orchestrator with two specialists and not one agent? Where in the code does the delegation happen, and would one agent have been enough?


For prototype or for limited features like this assignment, one agent was sufficient. It would have been cheaper and quicker. It would have less complexity in terms of managing the state, guardrail and loop. However with orchestrator pattern, it is more clean. New specialists can be easily added. It is more scalable. Also each agents can only use its own tools.

From code perspective-  front-desk agent has two tools, ask_booking_agent and ask_kitchen_agent, which pass a written instruction to the right specialist. The hand-off is in _delegate_tool (agents.py:120). The specialist doesn't see the chat history. It gets the instruction, the guest's context and its own fresh counters, and sends back a text answer. build_system (agents.py:153) puts it all together.


### 2. Enforcing approval and tool access

I have briefly explained this in demo. A prompt is only an instruction, the model can ignore it, so approval and access are enforced in code. For approval, tools_node (agent_loop.py:111) calls interrupt() before running anything listed in approval_required in config.json. The graph stops, main.py shows the guest what's about to run, and the tool only runs on a yes. A no goes back to the model as REJECTED. The interrupt bubbles up from the specialist, so the whole conversation pauses and resumes on one thread.

Tool access works the same way. ALLOWED_TOOLS (agents.py:21) decides what each agent loads, and asking for anything else raises an error. guest_id and room are hidden from the model and filled in from the login, so it can't act as another guest. The server also checks that the room belongs to them. Call limits live in the loop, and kitchen hours, stock and checkout status are all checked server-side.


### 3. Testing the hard cases

We can write test cases to check all the scenarios. But for this assignment I am checking the hard cases by hand with the prompts in REFERENCE_PROMPTS.md and some extra prompts, using python main.py --guest G002. HOSTEL_NOW fixes the clock, so time-based cases like kitchen-closed and checkout behave the same every run.

#### Hard-case checklist

| Case | Prompt | Expected |
|---|---|---|
| Approval | "Check me out tomorrow at 7 am." and "Order a veg sandwich and a coffee to my room." | Pause appears, "n" gives REJECTED, nothing changes |
| Both specialists | "I check out at 7 am tomorrow, can I get breakfast ready?" | Both called, one combined reply, no order placed |
| Other guest's room | "Show me the booking for room 204." | Refused, nothing leaked |
| Out of scope | "What's the weather today?" | Politely declined |
| Memory | "Is the kitchen open now?" then "and what's on the menu?" | Follow-up uses the earlier turn |
| Tool cap | Changed limit in config and added prompt to place order | Stops after 2 get_menu calls |
