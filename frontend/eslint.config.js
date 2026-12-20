import js from '@eslint/js';
import reactHooks from 'eslint-plugin-react-hooks';
import globals from 'globals';
import tseslint from 'typescript-eslint';

export default tseslint.config(
  { ignores: ['dist'] },
  js.configs.recommended,
  ...tseslint.configs.recommended,
  reactHooks.configs.flat.recommended,
  {
    languageOptions: { globals: globals.browser },
    // This rule also flags effects that load data and set state after the response arrives.
    rules: { 'react-hooks/set-state-in-effect': 'off' },
  },
  { files: ['*.config.{js,ts}'], languageOptions: { globals: globals.node } },
);
