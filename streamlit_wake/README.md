# Keep the Streamlit dashboard awake

The [GitHub Actions workflow](../.github/workflows/streamlit-wake.yml) opens the
public app in Chromium and clicks **Yes, get this app back up!** if Streamlit
shows the sleep page. It reports `app_content_loaded` after the configured
heading has stayed visible for 20 seconds. The selected district heading
appears in the default Price Patterns tab after the dashboard loads its saved
data and models.

## Activate on GitHub

1. Open the app URL in a signed-out browser. If Streamlit reports that the app
   is unavailable, check the deployment URL and sharing settings in Streamlit
   Community Cloud.
2. In the repository, open **Settings → Secrets and variables → Actions →
   Variables** and confirm both repository variables. Use **New repository
   variable** to add any missing values.

   | Name | Value |
   | --- | --- |
   | `STREAMLIT_URL` | `https://taipei-housing-analytics.streamlit.app/` |
   | `APP_EXPECTED_TEXT` | `Prices differ by district` |

3. Add the workflow and wake files to the repository's default branch,
   `main`, and enable GitHub Actions if needed.
4. Open **Actions → Wake Streamlit app → Run workflow**. In the run log, look
   for `app_content_loaded`. The `clicked_wake` field shows whether the
   browser clicked the wake button.

GitHub hosts the run, so your computer can be off. The schedule runs every
eight hours at **00:23, 08:23, and 16:23 Taiwan time**, leaving four hours of
buffer before Streamlit's 12-hour inactivity threshold. GitHub can delay or
drop scheduled runs and disables schedules in public repositories after 60
days of repository inactivity.
[Streamlit hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-hibernation)
· [GitHub Actions schedule](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)

## Run locally

From the repository root, use a separate Python 3.12 environment.

```sh
python -m pip install -r streamlit_wake/requirements.txt
python -m playwright install chromium
python -m unittest -v streamlit_wake.wake_app_tests
python streamlit_wake/wake_app.py --url "https://taipei-housing-analytics.streamlit.app/" --expected-text "Prices differ by district"
```

Add `--headed` to watch the browser. The script allows up to four minutes
after initial navigation for the heading to appear. On failure, check the
Actions log, the app's Streamlit Cloud logs, and the configured heading.
