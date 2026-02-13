import asyncio
from playwright.async_api import async_playwright

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        page = await browser.new_page()
        await page.goto("http://localhost:8810", wait_until="networkidle")
        
        coord = await page.query_selector(".workflow-item:has-text('Migration Coordinator')")
        if coord:
            await coord.click()
            await asyncio.sleep(1)
        
        print("Browser open - try resizing window now")
        while True:
            await asyncio.sleep(1)

asyncio.run(main())
