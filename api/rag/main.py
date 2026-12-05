#!/usr/bin/env python
# -*- coding:utf-8 _*-
"""
@author:quincy qiang
@license: Apache Licence
@file: main.py
@time: 2024/06/13
@contact: yanqiangmiffy@gamil.com
@software: PyCharm
@description: coding..
"""
import os
import sys
from dotenv import load_dotenv
load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# Make the repository root importable when started from api/rag.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from apps.app import create_app
from apps.config.app_config import AppConfig
from apps.core.rerank.views import rerank_router
from apps.core.judge.views import judge_router
from apps.core.parser.views import parse_router
from apps.core.citation.views import citation_router
from apps.core.refiner.views import refiner_router
from apps.core.rewrite.views import rewriter_router
import uvicorn

app_config = AppConfig()
app = create_app()
app.include_router(rerank_router, prefix="/gomate_tool", tags=["rerank"])
app.include_router(judge_router, prefix="/gomate_tool", tags=["judger"])
app.include_router(parse_router, prefix="/gomate_tool", tags=["parser"])
app.include_router(citation_router, prefix="/gomate_tool", tags=["citation"])
app.include_router(refiner_router, prefix="/gomate_tool", tags=["refiner"])
app.include_router(rewriter_router, prefix="/gomate_tool", tags=["rewrite"])

if __name__ == '__main__':
    uvicorn.run('main:app', host=app_config.API_HOST, port=app_config.API_PORT, workers=8, reload=True)
