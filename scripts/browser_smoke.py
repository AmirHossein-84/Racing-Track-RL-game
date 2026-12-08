"""Real Chromium browser end-to-end smoke and screenshot, run by CI."""
import os
import subprocess
import sys
import time
from playwright.sync_api import sync_playwright
from urllib.request import urlopen

def main():
    proc=subprocess.Popen([sys.executable,"-m","racing.web","--port","8765","--no-browser"])
    try:
        for i in range(100):
            try:
                with urlopen("http://127.0.0.1:8765/api/config",timeout=1): break
            except Exception:
                if proc.poll() is not None: raise RuntimeError("Server exited")
                time.sleep(.1)
        with sync_playwright() as p:
            browser=p.chromium.launch()
            page=browser.new_page(viewport={"width":1600,"height":1000},device_scale_factor=1)
            errors=[]; page.on("pageerror",lambda e: errors.append(str(e)))
            page.goto("http://127.0.0.1:8765")
            page.wait_for_function("document.querySelector('#map').options.length===4")
            page.wait_for_function("document.querySelector('#status').textContent==='Ready'")
            page.screenshot(path="studio-overview.png",full_page=True)
            page.select_option("#map","coastal"); page.wait_for_function("document.querySelector('#trackname').textContent==='Coastal Sprint'")
            page.click("#practice"); page.wait_for_function("document.querySelector('#status').textContent==='Race'")
            page.click("#follow"); page.locator("#track").click(); page.keyboard.down("w"); page.wait_for_timeout(800); page.keyboard.up("w")
            page.wait_for_function("Number(document.querySelector('#velocity').textContent)>0")
            page.screenshot(path="studio-race.png",full_page=True)
            page.click("#reset"); page.select_option("#map","oval"); page.select_option("#rate","0")
            page.click("#start"); page.wait_for_function("Number(document.querySelector('#updates').textContent)>0",timeout=60000)
            page.screenshot(path="studio-training.png",full_page=True)
            page.click("#stop"); page.wait_for_function("document.querySelector('#status').textContent==='Stopped'",timeout=60000)
            assert not errors,errors
            browser.close()
    finally:
        proc.terminate(); proc.wait(timeout=10)
if __name__=="__main__": main()
