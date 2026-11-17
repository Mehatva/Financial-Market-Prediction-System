import asyncio
import hashlib
import pyotp
import requests
import urllib.parse
from playwright.async_api import async_playwright
import logging

logger = logging.getLogger(__name__)


async def fill_vue_input(page, selector, value):
    """
    Fill a Vue.js v-model input properly.
    Passes selector+value as JS args (no f-string interpolation) to avoid syntax errors.
    Triggers native input/change events so Vue's v-model registers the value.
    """
    await page.click(selector)
    # Pass value as argument array — safe for any string content
    await page.evaluate(
        """([sel, val]) => {
            const el = document.querySelector(sel);
            if (!el) return;
            const nativeSetter = Object.getOwnPropertyDescriptor(
                window.HTMLInputElement.prototype, 'value'
            ).set;
            nativeSetter.call(el, val);
            el.dispatchEvent(new Event('input',  { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
        }""",
        [selector, value]
    )


async def get_request_code_headless(user_id, password, totp_secret, api_key):
    """Automated Flattrade login via Playwright + TOTP with Vue reactivity fix."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            args=["--no-sandbox", "--disable-setuid-sandbox", "--disable-dev-shm-usage"]
        )
        context = await browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        )
        page = await context.new_page()

        # --- Intercept the redirect to 127.0.0.1 (unreachable inside Docker) ---
        request_code_holder = {"code": None}

        async def handle_redirect(route, request):
            url = request.url
            logger.info(f"Route intercepted: {url[:100]}")
            # Flattrade redirects with 'code=' (not 'request_code=')
            if "code=" in url:
                parsed = urllib.parse.urlparse(url)
                qs = urllib.parse.parse_qs(parsed.query)
                # Try 'code' first, then 'request_code' as fallback
                code = qs.get("code", qs.get("request_code", [None]))[0]
                if code:
                    request_code_holder["code"] = code
                    logger.info(f"request_code captured: {code[:8]}...")
            await route.fulfill(status=200, body="OK")

        await page.route("**://127.0.0.1/**", handle_redirect)
        await page.route("**://localhost/**", handle_redirect)

        # --- Navigate ---
        auth_url = f"https://auth.flattrade.in/?app_key={api_key}"
        logger.info(f"Navigating to: {auth_url}")
        await page.goto(auth_url, wait_until="networkidle", timeout=30000)

        # --- Generate TOTP ---
        totp = pyotp.TOTP(totp_secret)
        otp_code = totp.now()
        logger.info(f"Generated TOTP (last 2 digits): **{otp_code[-2:]}")

        # --- Wait for User ID field ---
        try:
            await page.wait_for_selector("input[placeholder*='User']", timeout=10000)
        except Exception:
            logger.error("User ID input not found on page — check auth URL or API key")
            await browser.close()
            return None

        # --- Fill all 3 fields with Vue-compatible method ---
        await fill_vue_input(page, "input[placeholder*='User']", user_id)
        logger.info("Filled User ID")
        await asyncio.sleep(0.3)

        await fill_vue_input(page, "input[placeholder*='Password']", password)
        logger.info("Filled Password")
        await asyncio.sleep(0.3)

        await fill_vue_input(page, "input[placeholder*='OTP']", otp_code)
        logger.info("Filled OTP/TOTP")
        await asyncio.sleep(0.5)

        # --- Click Login button ---
        submitted = False
        # Vuetify buttons — try by visible text
        for label in ["Login", "Sign In", "LOG IN", "SIGN IN", "Submit", "Continue", "Proceed"]:
            try:
                btn = page.get_by_role("button", name=label, exact=False)
                if await btn.count() > 0:
                    await btn.first.click()
                    logger.info(f"Clicked button: '{label}'")
                    submitted = True
                    break
            except Exception:
                continue

        if not submitted:
            # Try any visible button that isn't "Back" or "Cancel"
            try:
                all_btns = page.locator("button:visible")
                count = await all_btns.count()
                for i in range(count):
                    btn = all_btns.nth(i)
                    txt = (await btn.inner_text()).strip()
                    if txt and not any(x in txt.lower() for x in ["back", "cancel", "close"]):
                        await btn.click()
                        logger.info(f"Clicked fallback button: '{txt}'")
                        submitted = True
                        break
            except Exception as e:
                logger.error(f"Fallback button click failed: {e}")

        if not submitted:
            await page.keyboard.press("Enter")
            logger.info("Pressed Enter as last resort")

        # --- Handle intermediate pages (e.g. "change your password" confirmation) ---
        await asyncio.sleep(2)
        if not request_code_holder["code"]:
            try:
                body_text = await page.inner_text("body")
                if "change your password" in body_text.lower():
                    logger.info("Detected password-change confirmation page. Clicking CONFIRM...")
                    confirm_clicked = False
                    for label in ["CONFIRM", "Confirm", "confirm", "OK", "Ok", "YES", "Yes", "Continue", "Proceed"]:
                        try:
                            btn = page.get_by_role("button", name=label, exact=False)
                            if await btn.count() > 0:
                                await btn.first.click()
                                logger.info(f"Clicked confirm button: '{label}'")
                                confirm_clicked = True
                                break
                        except Exception:
                            continue
                    if not confirm_clicked:
                        # Try clicking any link/button with CONFIRM text
                        try:
                            confirm_el = page.locator("text=CONFIRM").first
                            if await confirm_el.count() > 0:
                                await confirm_el.click()
                                logger.info("Clicked CONFIRM text element")
                                confirm_clicked = True
                        except Exception:
                            pass
                    if not confirm_clicked:
                        # Last resort: click any visible button
                        try:
                            all_btns = page.locator("button:visible, a:visible")
                            count = await all_btns.count()
                            for idx in range(count):
                                el = all_btns.nth(idx)
                                txt = (await el.inner_text()).strip()
                                if "confirm" in txt.lower() or "ok" in txt.lower():
                                    await el.click()
                                    logger.info(f"Clicked fallback confirm element: '{txt}'")
                                    confirm_clicked = True
                                    break
                        except Exception:
                            pass
                    if confirm_clicked:
                        await asyncio.sleep(2)  # Wait for page transition after confirm
            except Exception as e:
                logger.warning(f"Error checking for intermediate page: {e}")

        # --- Wait for request_code ---
        logger.info("Waiting for redirect with request_code...")
        for i in range(45):
            if request_code_holder["code"]:
                break
            url = page.url
            if "code=" in url or "request_code=" in url:
                parsed = urllib.parse.urlparse(url)
                qs = urllib.parse.parse_qs(parsed.query)
                code = qs.get("code", qs.get("request_code", [None]))[0]
                if code:
                    request_code_holder["code"] = code
                    logger.info(f"Got code from URL poll after {i+1}s")
                break
            await asyncio.sleep(1)

        request_code = request_code_holder["code"]
        final_url = page.url

        # --- Dump page body on failure for debugging ---
        if not request_code:
            try:
                body = await page.inner_text("body")
                logger.error(f"Page body on failure: {body[:800]}")
            except Exception:
                pass

        await browser.close()

        if request_code:
            logger.info("Successfully extracted request_code!")
        else:
            logger.error(f"Failed. Final URL: {final_url}")

        return request_code


def get_flattrade_access_token_headless(user_id, password, totp_secret, api_key, api_secret):
    """Fully automated Flattrade token acquisition using TOTP — no manual intervention."""
    logger.info("Starting Headless Flattrade Login (TOTP-automated)...")

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            request_code = pool.submit(
                lambda: asyncio.run(get_request_code_headless(user_id, password, totp_secret, api_key))
            ).result()
    else:
        request_code = asyncio.run(
            get_request_code_headless(user_id, password, totp_secret, api_key)
        )
        
    if not request_code:
        return None

    logger.info("Exchanging request_code for access_token...")
    hash_str = f"{api_key}{request_code}{api_secret}"
    api_secret_hash = hashlib.sha256(hash_str.encode()).hexdigest()

    payload = {
        "api_key": api_key,
        "request_code": request_code,
        "api_secret": api_secret_hash
    }

    try:
        response = requests.post(
            "https://authapi.flattrade.in/trade/apitoken",
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        response.raise_for_status()
        data = response.json()
        if data.get("stat") == "Ok" and "token" in data:
            logger.info("Access token retrieved successfully!")
            return data["token"]
        else:
            logger.error(f"Token exchange failed. Response: {data}")
            return None
    except Exception as e:
        logger.error(f"Exception during token exchange: {e}")
        return None
