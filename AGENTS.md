# Working on py-dealii

## Reserve one issue before writing code

For step-6, read [the tracker](https://github.com/dealii/py-dealii/issues/11)
and pick a child issue on the [board](https://github.com/orgs/dealii/projects/3/views/1).
Leave the tracker to the coordinator. For any milestone, read the live issue,
its acceptance criteria and its dependencies. Use the upstream issue even
when your branch lives on a fork.

Set `issue` to the number you intend to take. Run these checks before claiming,
again after posting the claim and once more after setting the label.

```sh
repo=dealii/py-dealii
: "${issue:?Set issue to the target issue number}"
issue_api="repos/$repo/issues/$issue"
gh issue view "$issue" -R "$repo" --json state,assignees,labels,closedByPullRequestsReferences
gh api --paginate "$issue_api/dependencies/blocked_by?per_page=100" \
  --jq '.[] | select(.state=="open") | [.number,.title] | @tsv'
gh api --paginate "$issue_api/comments?per_page=100" \
  --jq '.[] | [.id,.user.login,.body] | @tsv'
gh issue list -R "$repo" --state open --label in-progress --limit 200
```

Choose an open issue with no open blockers, active claim, `in-progress` label,
existing assignment or open PR covering the work. Check the timeline for
partial or stacked PRs too. If access is missing, ask the coordinator to check
and reserve it for you. Several workers may share the same GitHub account.

1. Post one claim. Save the returned numeric comment ID and URL. If the request
   times out, look for your token before retrying. Keep the claim comment intact.

```sh
token=$(python3 -c 'import uuid; print(uuid.uuid4())')
branch="work/$issue-$token"
gh api --method POST "$issue_api/comments" \
  -f body="CLAIM $token branch=$branch" --jq '[.id,.html_url] | @tsv'
```

2. Reread all pages. The earliest outstanding `CLAIM` by numeric GitHub
   comment ID wins. A `RELEASE <id>` ends that specific claim. A simultaneous
   loser posts `RELEASE <own-id> lost race`, leaves the label alone and
   chooses another issue. Never promote a losing claim when the winner leaves.
3. Only the winner runs `gh issue edit "$issue" -R "$repo" --add-label in-progress`.
   Reread the checks above. Start only when your claim is visible and first,
   the label is present and the issue is still available to you. Update the
   board to **In progress** if you have access. The label is a shared signal.
   This protocol relies on cooperating workers. Stop on inconsistent results,
   conflicting ownership or failed writes and resolve them with the coordinator.
   Recheck ownership after interruptions.

## Work in isolation and test the change

- Use a separate worktree on `$branch`, with separate build and test outputs.
  Start from current upstream `main` or an agreed prerequisite. Coordinate
  changes to shared exports, native registration, CMake and CI before editing.
- Read [contracts](docs/contracts.md), [work packages](docs/work-packages.md)
  and [verification](docs/verification.md). Keep the UFL compiler independently
  installable. Preserve native ownership, layout checks and existing callers.
- Add a regression for each feature or fix. Register it for CI discovery.
  Run focused tests and the affected integration paths on deal.II 9.8.0 and
  the development build where applicable. Follow the [CI workflows](.github/workflows)
  and [image checks](README.md#ci-images-and-local-checks). Check examples,
  links and commands for documentation changes. Record versions, commands,
  tested SHA, numerical tolerances, results, skips and remaining risks.
- Check the effective push URL before every push. Publish only the named
  branch on your personal fork. Keep upstream fetch-only with pushes disabled.
  Prefer rebase. Rebase stacked work onto the updated predecessor. For rewritten
  history use a branch-specific lease with the explicit expected remote SHA.

For a standard numbered chapter, add the English percent script at
`examples/stepN/stepN.py`. Follow the [catalog authoring contract](site/catalog/README.md)
for Gallery paths, optional data attribution and scientific checks. The site,
downloads and notebook image derive their entries from the script and the
pinned upstream inventory.

## Verify tutorials outside the lesson

- Keep percent scripts runnable with the installed package and their declared
  inputs. Use ordinary Python output and standard notebook displays. Keep
  rendering setup in the shared notebook tooling.
- Run the actual lesson in an isolated test directory with its inputs. Keep
  comparisons, numerical tolerances, assertions, replay and full reference
  runs under `tests/`. Preserve existing checks during migration. Follow the
  [external verification workflow](site/catalog/README.md#verify-the-lesson-outside-the-bundle).

## Link the PR or hand off the issue

- Keep the claim while working. Open a PR within your publication permissions.
  For a complete fix targeting `dealii/py-dealii:main` put `Closes #NN` in the
  PR body with the actual issue number. Verify the link on the issue and the
  board status. For partial work or a different base use `Refs #NN`, post the
  PR URL on the issue and keep the claim until the remaining work is covered
  or handed off. Never close the milestone tracker from a child PR.
- Once the closing PR is linked, the PR signals ownership through review.
  The owner removes the pre-PR label **before** posting the release below.
  Use the same sequence if stopping early, with progress, tests, branch and
  next steps in the handoff. Verify ownership immediately before removal.

```sh
: "${claim_id:?Use your numeric claim comment ID}" "${handoff:?Give the PR URL or handoff details}"
gh issue edit "$issue" -R "$repo" --remove-label in-progress &&
  gh issue comment "$issue" -R "$repo" --body "RELEASE $claim_id $handoff"
```

- Verify both changes. If a PR closes unmerged, reassess blockers and return
  unowned work to **Ready** or **Backlog** as appropriate. Start a fresh claim
  to resume. Only the owner or a coordinator who has confirmed the handoff may
  clear a reservation. Elapsed time alone never transfers ownership.
- Monitor checks on the final revision. Report failures and missing checks.
  Merge only with explicit authorization.

## Keep pull request checks complete

The required check on main is `Required PR checks`. The unfiltered
[PR workflow](.github/workflows/pr.yml) selects suites using
[the changed paths](.github/pr_checks.py). When adding a suite, register its
paths, output, reusable workflow call and dependency in the final check.
Test a matching change and an unrelated change. Keep deployment and
package publication limited to trusted events. Auto-merge is opt-in per PR.
