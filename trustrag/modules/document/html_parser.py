import chardet
import html_text
import readability

from trustrag.modules.document.utils import find_codec


def get_encoding(file):
    with open(file, 'rb') as f:
        tmp = chardet.detect(f.read())
        return tmp['encoding']


class HtmlParser:
    def parse(self, fnm):
        txt = ""
        if not isinstance(
            fnm, str):
            encoding = find_codec(fnm)
            txt = fnm.decode(encoding, errors="ignore")
        else:
            with open(fnm, "r", encoding=get_encoding(fnm)) as f:
                txt = f.read()

        html_doc = readability.Document(txt)
        title = html_doc.title()
        content = html_text.extract_text(html_doc.summary(html_partial=True))
        txt = f'{title}\n{content}'
        sections = txt.split("\n")
        return sections


if __name__ == '__main__':
    import sys

    hp = HtmlParser()
    contents = hp.parse(sys.argv[1])
    print(contents)
