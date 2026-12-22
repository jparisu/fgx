// Minimal DOM for running apps/experiments/js/app.js under node --test.
// It covers only what app.js uses: parsing index.html, element lookup and
// creation, form control state, events, and a few selectors.

const VOID_TAGS = new Set(["input", "meta", "link", "br", "img", "hr", "source"]);
const TOKEN = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-zA-Z0-9]+)\s*>|<([a-zA-Z0-9]+)((?:\s+[^\s=>]+(?:="[^"]*")?)*)\s*\/?>|([^<]+)/gi;
const ATTRIBUTE = /([^\s=]+)(?:="([^"]*)")?/g;

class ClassList {
  constructor(element) {
    this.element = element;
  }

  values() {
    return (this.element.getAttribute("class") ?? "").split(/\s+/).filter(Boolean);
  }

  contains(name) {
    return this.values().includes(name);
  }

  add(name) {
    if (!this.contains(name)) this.element.setAttribute("class", [...this.values(), name].join(" "));
  }

  remove(name) {
    this.element.setAttribute("class", this.values().filter((value) => value !== name).join(" "));
  }

  toggle(name, force = !this.contains(name)) {
    if (force) this.add(name);
    else this.remove(name);
    return force;
  }
}

export class FakeElement {
  constructor(document, tagName, attributes = {}) {
    this.ownerDocument = document;
    this.tagName = tagName.toUpperCase();
    this.attributes = new Map(Object.entries(attributes));
    this.childNodes = [];
    this.parentNode = null;
    this.listeners = new Map();
    this.classList = new ClassList(this);
    this.validity = { badInput: false };
    this.files = null;
    this.checkedState = this.attributes.has("checked");
    this.valueState = null;
    this.selected = false;
    this.noSelection = false;
  }

  get id() {
    return this.getAttribute("id") ?? "";
  }

  set id(value) {
    this.setAttribute("id", value);
  }

  get className() {
    return this.getAttribute("class") ?? "";
  }

  set className(value) {
    this.setAttribute("class", value);
  }

  get hidden() {
    return this.hasAttribute("hidden");
  }

  set hidden(value) {
    this.toggleAttribute("hidden", Boolean(value));
  }

  get disabled() {
    return this.hasAttribute("disabled");
  }

  set disabled(value) {
    this.toggleAttribute("disabled", Boolean(value));
  }

  get checked() {
    return this.checkedState;
  }

  set checked(value) {
    this.checkedState = Boolean(value);
  }

  get type() {
    return this.getAttribute("type") ?? (this.tagName === "INPUT" ? "text" : "");
  }

  set type(value) {
    this.setAttribute("type", value);
  }

  get children() {
    return this.childNodes.filter((node) => node instanceof FakeElement);
  }

  get textContent() {
    return this.childNodes.map((node) => (typeof node === "string" ? node : node.textContent)).join("");
  }

  set textContent(value) {
    this.replaceChildren(String(value));
  }

  get options() {
    return this.descendants().filter((element) => element.tagName === "OPTION");
  }

  get value() {
    if (this.tagName === "SELECT") {
      if (this.noSelection) return "";
      const option = this.options.find((item) => item.selected) ?? this.options[0];
      return option ? option.value : "";
    }
    if (this.tagName === "OPTION") return this.getAttribute("value") ?? this.textContent;
    return this.valueState ?? this.getAttribute("value") ?? "";
  }

  set value(value) {
    if (this.tagName === "SELECT") {
      let found = false;
      for (const option of this.options) {
        option.selected = !found && option.value === String(value);
        found ||= option.selected;
      }
      this.noSelection = !found;
      return;
    }
    if (this.tagName === "OPTION") this.setAttribute("value", value);
    else this.valueState = String(value);
  }

  getAttribute(name) {
    return this.attributes.has(name) ? this.attributes.get(name) : null;
  }

  setAttribute(name, value) {
    this.attributes.set(name, String(value));
  }

  hasAttribute(name) {
    return this.attributes.has(name);
  }

  removeAttribute(name) {
    this.attributes.delete(name);
  }

  toggleAttribute(name, force) {
    if (force) this.attributes.set(name, "");
    else this.attributes.delete(name);
  }

  append(...nodes) {
    for (const node of nodes) {
      if (node instanceof FakeElement) {
        node.parentNode?.removeChild(node);
        node.parentNode = this;
        this.childNodes.push(node);
      } else {
        this.childNodes.push(String(node));
      }
    }
    if (this.tagName === "SELECT") this.noSelection = false;
  }

  replaceChildren(...nodes) {
    for (const node of this.children) node.parentNode = null;
    this.childNodes = [];
    this.append(...nodes);
  }

  removeChild(node) {
    this.childNodes = this.childNodes.filter((child) => child !== node);
    node.parentNode = null;
  }

  descendants() {
    return this.children.flatMap((child) => [child, ...child.descendants()]);
  }

  addEventListener(type, listener) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(listener);
  }

  dispatchEvent(event) {
    event.target ??= this;
    for (const listener of this.listeners.get(event.type) ?? []) listener(event);
    return !event.defaultPrevented;
  }

  focus() {
    this.ownerDocument.activeElement = this;
  }

  matches(selector) {
    const [, tag, pseudo] = /^([a-z]+)?((?::[a-z]+(?:\([^)]*\))?)*)$/.exec(selector.trim()) ?? [];
    if (tag && this.tagName !== tag.toUpperCase()) return false;
    for (const [part] of pseudo.matchAll(/:[a-z]+(?:\([^)]*\))?/g)) {
      if (part === ":checked" && !this.checked) return false;
      if (part === ":not(:disabled)" && this.disabled) return false;
    }
    return true;
  }

  querySelectorAll(selector) {
    const parts = selector.split(",");
    return this.descendants().filter((element) => parts.some((part) => element.matches(part)));
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }
}

/** Fire an event the way a user action would. */
export function fire(element, type) {
  const event = {
    type,
    defaultPrevented: false,
    preventDefault() {
      this.defaultPrevented = true;
    },
  };
  element.dispatchEvent(event);
  return event;
}

/** Parse an HTML page into a document with the methods app.js calls. */
export function createDocument(html) {
  const document = { activeElement: null };
  const root = new FakeElement(document, "#document");
  const stack = [root];
  for (const match of html.matchAll(TOKEN)) {
    const [, closing, opening, attributeText, text] = match;
    const parent = stack[stack.length - 1];
    if (opening) {
      const attributes = {};
      for (const [, name, value] of (attributeText ?? "").matchAll(ATTRIBUTE)) attributes[name] = value ?? "";
      const element = new FakeElement(document, opening, attributes);
      parent.append(element);
      if (!VOID_TAGS.has(opening.toLowerCase())) stack.push(element);
    } else if (closing) {
      const index = stack.findLastIndex((element) => element.tagName === closing.toUpperCase());
      if (index > 0) stack.length = index;
    } else if (text && text.trim() !== "") {
      parent.append(text);
    }
  }
  document.root = root;
  document.getElementById = (id) => root.descendants().find((element) => element.id === id) ?? null;
  document.createElement = (tag) => new FakeElement(document, tag);
  document.createRange = () => ({ selectNodeContents() {} });
  return document;
}

/** Constructor with the signature of the browser's Option. */
export function optionClass(document) {
  return class Option extends FakeElement {
    constructor(text = "", value) {
      super(document, "option", value === undefined ? {} : { value: String(value) });
      this.append(String(text));
    }
  };
}
