# Ambiguity audit: rule for settling disagreements

Two raters labelled 150 distinct mistakes (`audits/ambiguity.csv`) independently. On the 66 where they
disagree, one settler (Nishaant) gives a final label with this rule, applied the same way to every item,
without opening `audits/ambiguity_key.csv` (so the model and list size behind each mistake stay hidden).
The raters' own labels are kept as they are; the agreement (kappa) is computed from them, not from the
settled labels.

## The question

Is the picked tool a **valid alternative**: would it also satisfy the request, about as well as the gold
tool? (Project plan: "the near neighbor may also satisfy the query".) Answer `yes` or `no` from the tool
descriptions as written, not from knowledge of the real products.

## Rules

1. **Capability, not topic.** Sharing a topic with the request is not enough. The picked tool's
   description must show it can do the main thing the request asks for. An image search cannot make a
   custom T-shirt; a reminders app cannot fix a crashing app.
2. **The main need, not every detail.** Judge the request's main need. Do not require the description to
   mention every qualifier or sub-request; if the picked tool handles the main need about as well as the
   gold tool, answer `yes`.
3. **General web search and browsing.** For an information request that public web pages can answer
   (advice, how-to, reviews, listings, forecasts, news), a general web-search or browsing tool is a valid
   alternative: `yes`. For a request that needs a specific action (create, book, send, design) or
   specialised data (live rankings, market keyword data, a proprietary database), it is not: `no`.
4. **The user's own data or accounts.** If the request is about the user's own data or accounts (my
   portfolio, my cart, my team's tasks), the picked tool must state that it can access that kind of data;
   otherwise `no`.
5. **When the gold label itself does not fit the request.** Judge the picked tool on its own with rules
   1 to 4. Do not answer `yes` only because the gold tool is also a poor fit; note "gold does not fit" in
   the reason.
6. **No actionable request.** If the request asks for nothing a tool could do (a question about the
   assistant's own preferences, a request for clarification), answer `no` unless the picked tool is plainly
   the natural handler.
7. **Still unsure:** `no`. This keeps the mistake counted as an error, so rescoring never
   overstates how many errors were acceptable.

## Procedure

- Work through `audits/ambiguity_settle.csv` in its row order, in one sitting.
- Fill `final` with exactly `yes` or `no`, and `reason` with one short line naming the rule used
  (for example "R1: same topic, cannot create apparel").
- The raters appear as A and B; their labels and notes are shown for context, not as votes.
- Do not change any other column, and do not open the key until every `final` is filled.
