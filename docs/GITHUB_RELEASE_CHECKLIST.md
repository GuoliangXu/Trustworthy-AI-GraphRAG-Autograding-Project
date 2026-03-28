# GitHub Release Checklist

Use this checklist before making the repository public.

## Metadata

1. Confirm the final paper title and replace any draft wording in the README.
2. Add the final author list and affiliation details.
3. Add a `LICENSE` file that matches your intended reuse policy.
4. Add a formal citation file such as `CITATION.cff` if you want GitHub citation support.

## Cleanup

1. Double-check that `.env`, credentials, and private datasets are excluded.
2. Keep only the figures and result files you are comfortable releasing publicly.
3. Remove any reviewer-only, submission-only, or unpublished supplementary materials.

## Suggested publish flow

```bash
git add graphrag-aaai-autograding
git commit -m "Create GitHub-ready AAAI GraphRAG autograding project"
```

If you use GitHub CLI:

```bash
gh repo create graphrag-aaai-autograding --public --source=graphrag-aaai-autograding --remote=origin
git push -u origin main
```

If you prefer the GitHub website:

1. Create an empty repository.
2. Add the remote URL locally.
3. Push the folder contents.
