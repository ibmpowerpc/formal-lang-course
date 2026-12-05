from antlr4 import CommonTokenStream, InputStream, ParseTreeWalker, ParserRuleContext
from antlr4.Token import Token
from antlr4.error.ErrorListener import ErrorListener
from antlr4.tree.Tree import ParseTreeListener

from project.generated.ProgramLexer import ProgramLexer
from project.generated.ProgramParser import ProgramParser


class _SyntaxErrors(ErrorListener):
    def __init__(self):
        self.has_errors = False

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):
        self.has_errors = True


def program_to_tree(program: str) -> tuple[ParserRuleContext, bool]:
    errors = _SyntaxErrors()
    lexer = ProgramLexer(InputStream(program))
    lexer.removeErrorListeners()
    lexer.addErrorListener(errors)
    parser = ProgramParser(CommonTokenStream(lexer))
    parser.removeErrorListeners()
    parser.addErrorListener(errors)
    tree = parser.prog()
    return tree, not errors.has_errors


class _TreeVisitor(ParseTreeListener):
    def __init__(self):
        self.count = 0
        self.tokens = []

    def enterEveryRule(self, ctx):
        self.count += 1

    def visitTerminal(self, node):
        self.count += 1
        if node.symbol.type != Token.EOF:
            self.tokens.append(node.getText())

    def visitErrorNode(self, node):
        self.count += 1
        self.tokens.append(node.getText())


def nodes_count(tree: ParserRuleContext) -> int:
    visitor = _TreeVisitor()
    ParseTreeWalker.DEFAULT.walk(visitor, tree)
    return visitor.count


def tree_to_program(tree: ParserRuleContext) -> str:
    visitor = _TreeVisitor()
    ParseTreeWalker.DEFAULT.walk(visitor, tree)
    return " ".join(visitor.tokens)
