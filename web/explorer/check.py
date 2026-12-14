"""Offline integration checks for the web/explorer static bundle."""
from html.parser import HTMLParser
from struct import unpack_from
from unittest import TestCase, main
from build import ROOT, DEMO, extract, render


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.ids = []
        self.links = []
        self.downloads = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, pairs):
        attrs = dict(pairs)
        if 'id' in attrs:
            self.ids.append(attrs['id'])
        if 'download' in attrs:
            self.downloads.append(attrs['href'])
        for key in ('href', 'src'):
            if key in attrs:
                self.links.append(attrs[key])


class ExplorerTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = DEMO.read_text(encoding='utf-8')
        cls.raw = extract(cls.html)
        cls.home = Page((ROOT / 'index.html').read_text(encoding='utf-8'))
        cls.viewer = Page(cls.html)

    def test_reproducible(self):
        self.assertEqual(render(self.raw), self.html)

    def test_corrupt_inputs(self):
        for sample in (b'', self.raw[:-1], b'XXXX' + self.raw[4:]):
            with self.assertRaises(ValueError):
                render(sample)
        with self.assertRaises(ValueError):
            extract('<html></html>')

    def test_sample_count_and_caption(self):
        magic, count = unpack_from('<4sI', self.raw)
        self.assertEqual((magic, count), (b'LUM1', 58188))
        offset, points, active = 8, 0, 0
        for _ in range(count):
            start, stop, speed = unpack_from('<BBH', self.raw, offset)
            self.assertTrue(0 <= start < stop <= 199)
            self.assertGreater(speed, 0)
            n = stop - start + 1
            points += n
            active += start <= 74 <= stop
            offset += 4 + n * 6
        self.assertEqual((offset, points, active), (len(self.raw), 1235435, 6397))

    def test_links_and_download(self):
        self.assertIn('explorer.html', self.home.downloads)
        for page in (self.home, self.viewer):
            self.assertEqual(len(page.ids), len(set(page.ids)))
            self.assertIn('https://doi.org/10.5281/zenodo.10204813', page.links)
            self.assertIn('https://creativecommons.org/licenses/by/4.0/', page.links)
            for link in page.links:
                if link.startswith('#'):
                    self.assertIn(link[1:], page.ids)
                elif not link.startswith('https://'):
                    self.assertTrue((ROOT / link).is_file(), link)
                    self.assertGreater((ROOT / link).stat().st_size, 0)


if __name__ == '__main__':
    main(verbosity=2)
