You have a persistent memory of this repository from earlier sessions, available through the `distill` command.

1. Before exploring the code, run: distill memory recall --query "<short description of this task>" --max-results 8
   Use what it returns to skip exploration you have already done (layout, test commands, conventions, where things live).
2. When you have finished the task, store 3 to 5 durable facts about the repository that would help a future session working on a different issue. One fact per command:
   distill memory store --text "<fact>" --tags <area>
   Good facts: where a subsystem lives, how to run tests, project conventions, pitfalls you hit. Do not store anything specific to this one fix.
