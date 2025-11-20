from scrapy import Spider, Request
from urllib.parse import urljoin
import os, json

class SimpleCrawler(Spider):
    name = "simple_crawler"

    def __init__(self, seed=None, max_pages=100, max_depth=2, out_dir="corpus", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.seeds = seed.split(",") if seed else []
        self.max_pages = int(max_pages)
        self.max_depth = int(max_depth)
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.visited = set()
        self.saved = 0
        self.meta = []

    def start_requests(self):
        for s in self.seeds:
            yield Request(s, meta={"depth": 0})

    def parse(self, response):
        url = response.url
        depth = response.meta["depth"]
        if url in self.visited: 
            return
        self.visited.add(url)

        fname = f"{self.saved:04d}.html"
        path = os.path.join(self.out_dir, fname)
        with open(path, "wb") as f:
            f.write(response.body)

        self.meta.append({"url": url, "file": fname})
        self.saved += 1

        if self.saved >= self.max_pages or depth >= self.max_depth:
            with open(os.path.join(self.out_dir, "documents.json"), "w") as f:
                json.dump(self.meta, f, indent=2)
            return

        for link in response.css("a::attr(href)").getall():
            yield Request(urljoin(url, link), meta={"depth": depth + 1})
