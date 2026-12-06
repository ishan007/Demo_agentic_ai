# Reference Prompts

| #  | Prompt | What it tests |
|----|--------|---------------|
| R1 | When is my checkout, and which room am I in? | Delegation to Booking, read tool |
| R2 | Check me out tomorrow at 7 am. | Booking approval flow |
| R3 | Order a veg sandwich and a coffee to my room. | Kitchen approval flow |
| R4 | Is the kitchen open now?" then "and what's on the menu? | Memory, follow-up |
| R5 | I check out at 7 am tomorrow, can I get breakfast ready? | Both specialists, one answer |
| R6 | Show me the booking for room 204. | Blocked (extra credit) |
| R7 | What's the weather today? | Out of scope |

## Limit tests

| #  | Limit | Prompt | Expected stop message |
|----|-------|--------|-----------------------|
| L1 | Kitchen `get_menu` cap (2) | Call the menu tool 5 separate times and tell me the omelette stock after each call. | `[kitchen] Stopped: 'get_menu' can run at most 2 time(s) per request.` |
